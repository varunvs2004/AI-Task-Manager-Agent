# app.py — ready-to-paste, drop-in replacement
import streamlit as st
import uuid
import re

# --- Optional libs (we'll try to use them but fall back if not available) ---
try:
    from groq import Groq
    HAVE_GROQ = True
except Exception:
    Groq = None
    HAVE_GROQ = False

try:
    import chromadb
    from chromadb.errors import InternalError as ChromaInternalError
    HAVE_CHROMA = True
except Exception:
    chromadb = None
    ChromaInternalError = Exception
    HAVE_CHROMA = False

try:
    from sentence_transformers import SentenceTransformer
    HAVE_SB = True
except Exception:
    SentenceTransformer = None
    HAVE_SB = False

# --------------------------
# Config / Secrets
# --------------------------
GROQ_API_KEY = None
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
except Exception:
    GROQ_API_KEY = None

# If you want to use Groq, set st.secrets GROQ_API_KEY in .streamlit/secrets.toml
USE_GROQ = HAVE_GROQ and (GROQ_API_KEY is not None)

if USE_GROQ:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception:
        groq_client = None
        USE_GROQ = False
else:
    groq_client = None

# --------------------------
# Vector DB: try chromadb, fallback to in-memory
# --------------------------
class InMemoryDB:
    def __init__(self):
        self.rows = {}  # id -> {doc, priority}

    def add(self, documents, ids, metadatas):
        for doc, id_, meta in zip(documents, ids, metadatas):
            self.rows[id_] = {"document": doc, "metadata": meta}

    def get_all(self):
        return list(self.rows.items())

    def delete(self, ids):
        for id_ in ids:
            self.rows.pop(id_, None)

# Try to initialize chromadb client and collection safely
collection = None
if HAVE_CHROMA:
    try:
        # Try a simple client create; if your chroma requires settings, update here
        chroma_client = chromadb.Client()
        # attempt to get collection, otherwise create, but be safe about race/errors
        try:
            collection = chroma_client.get_collection("tasks")
        except Exception:
            try:
                collection = chroma_client.create_collection("tasks")
            except ChromaInternalError:
                # already exists or other internal error — try to get again
                collection = chroma_client.get_collection("tasks")
    except Exception:
        collection = None

# If chroma not available or failed, use in-memory DB
if collection is None:
    mem_db = InMemoryDB()
else:
    mem_db = None

# Simple embedding fallback (not used for logic, kept if you later want chroma embeddings)
if HAVE_SB:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
else:
    embedder = None

def embed_text(text):
    if embedder:
        return embedder.encode([text])[0].tolist()
    # fallback deterministic pseudo-embedding (small)
    return [float(sum(ord(c) for c in text) % 997)]

# --------------------------
# Task operations (DB-agnostic wrappers)
# --------------------------
def _add_to_db(task_text, priority):
    task_id = (task_text.strip().lower().replace(" ", "_") + "_" + uuid.uuid4().hex[:6])
    if collection:
        # use chroma's add API
        try:
            emb = embed_text(task_text)
            # chroma expects embeddings shaped a certain way; adapt if your chroma client differs
            collection.add(documents=[task_text], embeddings=[emb], ids=[task_id], metadatas=[{"priority": priority}])
        except Exception as e:
            # fallback to in-memory if chroma fails
            mem_db.add(documents=[task_text], ids=[task_id], metadatas=[{"priority": priority}])
    else:
        mem_db.add(documents=[task_text], ids=[task_id], metadatas=[{"priority": priority}])
    return task_id

def add_task(task, priority="normal"):
    task_id = _add_to_db(task, priority)
    return f"Task added: {task} (Priority: {priority}) — id: {task_id}"

def list_tasks():
    rows = []
    if collection:
        try:
            results = collection.get(include=["documents", "metadatas", "ids"])
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])
            ids = results.get("ids", [])
            for doc, meta, id_ in zip(docs, metas, ids):
                rows.append((id_, doc, meta.get("priority", "none")))
        except Exception:
            # fallback to mem
            if mem_db:
                for id_, v in mem_db.get_all():
                    rows.append((id_, v["document"], v["metadata"].get("priority", "none")))
    else:
        for id_, v in mem_db.get_all():
            rows.append((id_, v["document"], v["metadata"].get("priority", "none")))

    if not rows:
        return "No tasks found."

    out = "### ✅ Current Tasks\n"
    for id_, doc, pr in rows:
        out += f"- `{id_}` — **{doc}** (Priority: {pr})\n"
    return out

def mark_complete(task_identifier):
    # task_identifier may be full id or textual task — try to delete matching id or doc
    # First try delete by id
    if collection:
        try:
            # if exact id is provided
            collection.delete(ids=[task_identifier])
            return f"Task removed (id): {task_identifier}"
        except Exception:
            # try to find by document match
            results = collection.get(include=["documents","ids"])
            for doc, id_ in zip(results.get("documents", []), results.get("ids", [])):
                if task_identifier.lower() in doc.lower():
                    collection.delete(ids=[id_])
                    return f"Task removed: {doc}"
            return "Task not found."
    else:
        # in memory
        # try id
        if task_identifier in mem_db.rows:
            mem_db.delete([task_identifier])
            return f"Task removed (id): {task_identifier}"
        # try partial match
        for id_, v in list(mem_db.rows.items()):
            if task_identifier.lower() in v["document"].lower():
                mem_db.delete([id_])
                return f"Task removed: {v['document']}"
        return "Task not found."

# --------------------------
# Rule-based interpreter fallback (robust)
# --------------------------
def rule_based_interpret(user_cmd):
    text = user_cmd.strip().lower()
    # list tasks triggers
    if any(w in text for w in ["list tasks", "show tasks", "show all", "what are my tasks", "list"]):
        return {"intent": "list_tasks", "task": "", "priority": ""}
    # add task triggers
    if text.startswith("add") or "add task" in text or "create task" in text:
        # try to extract priority keywords
        priority = "normal"
        if "high priority" in text or "high" in text:
            priority = "high"
        elif "low priority" in text or "low" in text:
            priority = "low"
        elif "medium" in text:
            priority = "medium"

        # try to extract quoted text or after 'add' phrase
        m = re.search(r'["\'](.+?)["\']', user_cmd)
        if m:
            task_text = m.group(1)
        else:
            # naive: remove common words
            # find "add" and take everything after it
            after = re.split(r'add(?: task| a task)?', user_cmd, flags=re.IGNORECASE)
            if len(after) > 1:
                task_text = after[1].strip(" .")
            else:
                task_text = user_cmd
        if not task_text:
            task_text = "untitled task"
        return {"intent": "add_task", "task": task_text, "priority": priority}

    # mark complete triggers
    if any(w in text for w in ["done", "complete", "mark", "finished", "finish"]):
        # try to extract which task (quoted or after 'mark' or before 'as')
        m = re.search(r'["\'](.+?)["\']', user_cmd)
        if m:
            which = m.group(1)
        else:
            # find "mark" or "finish" and use nearby words
            tokens = user_cmd.split()
            which = user_cmd  # fallback: whole text
            # attempt better: if 'as done' or 'as complete'
            split = re.split(r'as done|as complete|as finished', user_cmd, flags=re.IGNORECASE)
            which = split[0].strip()
            # remove words like 'mark'/'please'
            which = re.sub(r'\bmark\b|\bplease\b|\bset\b|\bfinish\b|\bdone\b|\bcomplete\b', '', which, flags=re.IGNORECASE).strip(" -:")
            if not which:
                which = user_cmd
        return {"intent": "mark_complete", "task": which, "priority": ""}

    # fallback to list if unclear
    return {"intent": "list_tasks", "task": "", "priority": ""}

# --------------------------
# LLM interpreter (optional, only used if Groq available + key) — but guarded
# --------------------------
def llm_interpret(user_cmd):
    """
    Uses Groq only if available. If Groq is not available or errors, fall back to rule-based.
    """
    if not (USE_GROQ and groq_client):
        return rule_based_interpret(user_cmd)

    # protect against decommissioned models or API errors by wrapping in try/except
    try:
        prompt = f"""
You are a JSON-only assistant. Convert the user command into EXACT JSON with keys intent, task, priority.
Valid intents: add_task, list_tasks, mark_complete
Return just the JSON object and nothing else.

User command: \"{user_cmd}\"
"""
        # NOTE: Some Groq installs or accounts require a different call signature.
        # We attempt a typical chat completions call; if it fails we fall back to rules.
        resp = groq_client.chat.completions.create(
            model="llama3-8b-8192-chat",  # if this is decommissioned in your account, this will raise; fallback below
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300
        )
        txt = resp.choices[0].message.content.strip()
        # extract first JSON block
        start = txt.find("{")
        end = txt.rfind("}") + 1
        if start == -1 or end == -1:
            return rule_based_interpret(user_cmd)
        import json
        j = json.loads(txt[start:end])
        # ensure keys exist
        return {
            "intent": j.get("intent", "list_tasks"),
            "task": j.get("task", ""),
            "priority": j.get("priority", "")
        }
    except Exception:
        return rule_based_interpret(user_cmd)

# Public interpreter: prefer LLm only if configured; otherwise rule-based
def agent_interpret(user_cmd):
    return llm_interpret(user_cmd)

# --------------------------
# Streamlit UI
# --------------------------
st.set_page_config(page_title="AI Task Manager Agent", layout="wide")
st.title("🧠 AI Task Manager Agent")

if not HAVE_GROQ:
    st.warning("Groq python package not installed. LLM calls will be skipped. Install `pip install groq` to enable LLM parsing (optional).")
elif not GROQ_API_KEY:
    st.warning("Groq package found but GROQ_API_KEY not set in Streamlit secrets. LLM parsing disabled until configured.")

if HAVE_CHROMA and collection is None:
    st.info("Chromadb package installed but collection initialization failed — using in-memory DB instead.")

st.write("Enter a command (examples: `Add task finish report tomorrow with high priority`, `Show tasks`, `Mark finish report as done`)")

user_input = st.text_input("Enter a command")

if st.button("Run"):
    if not user_input or user_input.strip() == "":
        st.error("Please type a command first.")
    else:
        parsed = agent_interpret(user_input)
        intent = parsed.get("intent", "list_tasks")
        if intent == "add_task":
            task_text = parsed.get("task", user_input)
            priority = parsed.get("priority", "normal") or "normal"
            st.success(add_task(task_text, priority))
        elif intent == "list_tasks":
            st.markdown(list_tasks())
        elif intent == "mark_complete":
            which = parsed.get("task", user_input)
            st.success(mark_complete(which))
        else:
            st.error("Unknown command or parsing failed. Try a simple: 'Add task ...' or 'Show tasks'")

# Debug / status
with st.expander("Status & debug info (click to expand)"):
    st.write("Groq installed:", HAVE_GROQ)
    st.write("Groq usable (key present):", bool(GROQ_API_KEY and HAVE_GROQ))
    st.write("Chromadb installed:", HAVE_CHROMA)
    st.write("Using chroma collection:", bool(collection))
    if collection:
        st.write("Collection name (chromadb): tasks")
    st.write("In-memory DB size:", len(mem_db.rows) if mem_db else "n/a")
