"""Shared config + code copied from the project appendix.

Usage in a notebook on the cluster (first cell):
    see the setup cell of any notebook (bucket is read from cluster metadata)

No project id or bucket name is hard-coded: on Dataproc they come from the
VM metadata server; elsewhere set HN_PROJECT / HN_BUCKET env vars.

After editing this file: re-upload it to GCS and restart the kernel
(workers cache the old copy; importlib.reload does not reach them).
"""
import html
import os
import re
import time
import urllib.request

from pyspark.sql import functions as F
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StringType

# ---- config --------------------------------------------------------------
def gce_metadata(path):
    """Read a value from the GCE metadata server (works on every Dataproc VM)."""
    req = urllib.request.Request(
        f"http://metadata.google.internal/computeMetadata/v1/{path}",
        headers={"Metadata-Flavor": "Google"})
    return urllib.request.urlopen(req, timeout=5).read().decode()


def _setting(env, md_path):
    if os.environ.get(env):
        return os.environ[env]
    try:
        return gce_metadata(md_path)
    except OSError as e:
        raise RuntimeError(f"not on a GCE VM: set the {env} env var") from e


PROJECT = _setting("HN_PROJECT", "project/project-id")
BUCKET = _setting("HN_BUCKET", "instance/attributes/dataproc-bucket")  # the --bucket of the cluster
B = f"gs://{BUCKET}/project"
RAW             = f"{B}/raw"              # step 2
VERTICES        = f"{B}/vertices"         # step 3
EDGES           = f"{B}/edges"            # step 3
CC              = f"{B}/cc"               # step 4
TREE            = f"{B}/tree"             # step 5 (id, story_id, depth, ...)
PICKED          = f"{B}/picked"           # step 6f
SAMPLE          = f"{B}/sample"           # step 6g
COMMENT_CONTEXT = f"{B}/comment_context"  # step 7
CODED_CLAUDE    = f"{B}/coded_claude"     # step 9
CODED_OPENAI    = f"{B}/coded_openai"     # step 9
CODED           = f"{B}/coded"            # step 10e
CHECKPOINTS     = f"{B}/checkpoints"      # step 4b
WINDOW = "timestamp >= '2023-01-01' AND timestamp < '2024-01-01'"
HN_TABLE = "bigquery-public-data.hacker_news.full"

MODEL = {"claude": "claude-haiku-5-5", "openai": "gpt-5.4-nano"}
OUT_SCHEMA = ("comment_id long, status string, result string, "
              "n_in int, n_out int, n_cached int, secs double")
LABEL_SCHEMA = "tone string, stance string, confidence int"


# ---- step 2: BigQuery ----------------------------------------------------
def read_hn(spark, type_filter="type IN ('story', 'comment')", columns=None):
    """Read one year of HN from BigQuery (WINDOW + extra filter)."""
    if columns is None:
        columns = ["id", "type", "parent", "timestamp", "dead", "deleted",
                   "descendants", "title", "url"]
    return (spark.read.format("bigquery")
            .option("table", HN_TABLE)
            .option("parentProject", PROJECT)
            .option("filter", f"{WINDOW} AND {type_filter}")
            .load()
            .select(*columns))


# ---- step 7: clean + comment context -------------------------------------
def clean_text(t):
    """Strip HTML tags/entities and collapse whitespace (plain Python)."""
    if t is None:
        return None
    t = re.sub(r"<[^>]+>", " ", t.replace("<p>", "\n"))
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


clean = F.udf(clean_text, StringType())  # not "string": parsing that needs a SparkContext, which workers lack


def comment_texts(spark):
    """(comment_txt, parent_txt) from BigQuery, renamed for the step 7 joins."""
    txt = read_hn(spark, "type = 'comment'", ["id", "text"])
    comment_txt = txt.select(col("id").alias("cid"), col("text").alias("c_text"))
    parent_txt = txt.select(col("id").alias("pid2"), col("text").alias("p_text"))
    return comment_txt, parent_txt


def build_comment_context(sample_comments, comment_txt, parent_txt, story_info):
    """Step 7 join from the PDF.

    sample_comments: step 6g result (id, parent, story_id, depth, ...)
    story_info:      (s_id, story_title, domain) -- you build this from your stories
    """
    out = (sample_comments
           .join(comment_txt, col("id") == col("cid"))
           .join(parent_txt, col("parent") == col("pid2"), "left")
           .join(story_info, col("story_id") == col("s_id"))
           .withColumn("comment_text", clean("c_text"))
           .withColumn("parent_text",
                       F.when(col("depth") == 1, F.lit(None).cast("string"))
                        .otherwise(F.coalesce(clean("p_text"),
                                              F.lit("[parent comment unavailable]"))))
           .filter(F.length("comment_text") >= 20)
           .withColumnRenamed("id", "comment_id"))
    cols = ["comment_id", "story_id", "depth", "split", "story_title",
            "domain", "parent_text", "comment_text"]
    return out.select(*[c for c in cols if c in out.columns])  # "split" is optional


# ---- steps 8-9: LLM calls ------------------------------------------------
def make_client(provider, api_key):
    """Create inside each mapInPandas partition (one client per partition)."""
    if provider == "claude":
        import anthropic
        return anthropic.Anthropic(api_key=api_key)
    from openai import OpenAI
    return OpenAI(api_key=api_key)


def call_model(client, provider, system_text, user_text):
    """Returns (text, n_in, n_out, n_cached, secs)."""
    t0 = time.time()
    if provider == "claude":
        r = client.messages.create(
            model=MODEL["claude"], max_tokens=200, thinking={"type": "disabled"},
            system=[{"type": "text", "text": system_text,
                     "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_text}])
        u = r.usage
        text = "".join(b.text for b in r.content if b.type == "text")
        n_cached = u.cache_read_input_tokens
        n_in = u.input_tokens + u.cache_creation_input_tokens + n_cached
        n_out = u.output_tokens
    else:
        r = client.chat.completions.create(
            model=MODEL["openai"], temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system_text},
                      {"role": "user", "content": user_text}])
        text = r.choices[0].message.content
        n_in, n_out = r.usage.prompt_tokens, r.usage.completion_tokens
        n_cached = r.usage.prompt_tokens_details.cached_tokens
    return text, n_in, n_out, n_cached, time.time() - t0


def build_user_text(r):
    """User message for one comment row (everything after the codebook)."""
    replying = r.parent_text if r.parent_text else "the story itself"
    return (f"Story title: {r.story_title}\nReplying to: {replying}\n"
            f"<comment>\n{r.comment_text}\n</comment>")


# ---- step 11: labels + tree graph ----------------------------------------
def labeled_graph(spark, coded_path=CODED, tree_path=TREE,
                  edges_path=EDGES, picked_path=PICKED):
    """GraphFrame of the sampled stories' threads with tone/stance/confidence."""
    from graphframes import GraphFrame
    tree = spark.read.parquet(tree_path)
    edges = spark.read.parquet(edges_path)
    picked = spark.read.parquet(picked_path)

    labels = (spark.read.parquet(coded_path).filter("status = 'ok'")
              .select("comment_id", from_json("result", LABEL_SCHEMA).alias("j"))
              .select("comment_id", "j.*"))
    lv = tree.join(labels, tree.id == labels.comment_id, "left").drop("comment_id")
    keep = picked.select(col("sid").alias("story_id"))
    nodes = lv.join(keep, "story_id", "left_semi")
    nid = nodes.select(col("id").alias("nid"))
    edges_s = (edges
               .join(nid.withColumnRenamed("nid", "s"), col("src") == col("s"), "left_semi")
               .join(nid.withColumnRenamed("nid", "d"), col("dst") == col("d"), "left_semi"))
    return GraphFrame(nodes, edges_s)
