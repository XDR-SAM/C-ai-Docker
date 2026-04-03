import os
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Optional

import gradio as gr
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from pymongo import MongoClient
from llama_cpp import Llama

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MONGO_URI  = os.environ.get("MONGO_URI", "")
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/model.gguf")

# ─────────────────────────────────────────────
# DB
# ─────────────────────────────────────────────
mongo        = MongoClient(MONGO_URI)
db           = mongo["campusflow"]
users_col    = db["users"]
sessions_col = db["sessions"]
context_col  = db["context"]
settings_col = db["settings"]

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
print("Loading model...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=2,
    n_batch=512,
    verbose=False
)
print("Model loaded!")

# ─────────────────────────────────────────────
# AUTH HELPERS
# ─────────────────────────────────────────────
def hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def new_session(username: str) -> str:
    token = secrets.token_hex(32)
    sessions_col.insert_one({
        "token": token,
        "username": username,
        "expires": datetime.utcnow() + timedelta(hours=12)
    })
    return token

def get_user(token: str) -> Optional[dict]:
    if not token:
        return None
    s = sessions_col.find_one({"token": token, "expires": {"$gt": datetime.utcnow()}})
    if not s:
        return None
    return users_col.find_one({"username": s["username"]})

def is_admin(token: str) -> bool:
    u = get_user(token)
    return bool(u and u.get("role") == "admin")

# ─────────────────────────────────────────────
# SYSTEM PROMPT BUILDER
# ─────────────────────────────────────────────
def build_prompt() -> str:
    s = settings_col.find_one({"key": "bot_name"})
    bot_name = s["value"] if s else "CampusFlow AI"

    s2 = settings_col.find_one({"key": "bot_intro"})
    intro = s2["value"] if s2 else f"You are {bot_name}, a helpful assistant. Answer questions clearly and briefly."

    qa_pairs = list(context_col.find({}, {"_id": 0, "q": 1, "a": 1}))

    prompt = intro + "\n\n"
    if qa_pairs:
        prompt += "Use the following knowledge to answer questions:\n\n"
        for item in qa_pairs:
            prompt += f"Q: {item['q']}\nA: {item['a']}\n\n"
    prompt += "If you don't know the answer, say so honestly. Keep replies short and helpful."
    return prompt

# ─────────────────────────────────────────────
# FASTAPI
# ─────────────────────────────────────────────
api = FastAPI()
api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ChatReq(BaseModel):
    message: str
    history: list = []

class LoginReq(BaseModel):
    username: str
    password: str

class RegisterReq(BaseModel):
    username: str
    password: str
    email: str = ""

@api.get("/")
def root():
    return RedirectResponse("/admin")

@api.get("/api/health")
def health():
    return {"status": "ok", "model": "Qwen2.5-0.5B-Q4_K_M"}

@api.post("/api/register")
def register(req: RegisterReq):
    if users_col.find_one({"username": req.username}):
        raise HTTPException(400, "Username taken")
    users_col.insert_one({
        "username": req.username,
        "email": req.email,
        "password": hash_pw(req.password),
        "role": "user",
        "created": datetime.utcnow()
    })
    return {"status": "registered", "note": "Set your role to admin in MongoDB Atlas"}

@api.post("/api/login")
def login(req: LoginReq):
    u = users_col.find_one({"username": req.username})
    if not u or u["password"] != hash_pw(req.password):
        raise HTTPException(401, "Wrong credentials")
    token = new_session(req.username)
    return {"token": token, "role": u["role"], "username": req.username}

@api.post("/api/chat")
def chat(req: ChatReq):
    try:
        system_prompt = build_prompt()
        messages = [{"role": "system", "content": system_prompt}]
        for turn in req.history[-4:]:
            messages.append({"role": "user",      "content": turn.get("user", "")})
            messages.append({"role": "assistant",  "content": turn.get("bot",  "")})
        messages.append({"role": "user", "content": req.message})

        resp = llm.create_chat_completion(
            messages=messages,
            max_tokens=300,
            temperature=0.7,
            stop=["<|im_end|>", "<|endoftext|>"]
        )
        reply = resp["choices"][0]["message"]["content"].strip()
        return {"reply": reply, "status": "ok"}
    except Exception as e:
        return {"reply": None, "status": "error", "detail": str(e)}

# ─────────────────────────────────────────────
# GRADIO ADMIN PANEL
# ─────────────────────────────────────────────
def gr_register(username, email, password):
    if users_col.find_one({"username": username}):
        return "❌ Username already taken."
    if not username or not password:
        return "❌ Username and password are required."
    users_col.insert_one({
        "username": username,
        "email": email,
        "password": hash_pw(password),
        "role": "user",
        "created": datetime.utcnow()
    })
    return "✅ Registered! Go to MongoDB Atlas → campusflow → users → set your role to 'admin' → then login."

def gr_login(username, password):
    u = users_col.find_one({"username": username})
    if not u or u["password"] != hash_pw(password):
        return "❌ Wrong credentials.", gr.update(visible=False), gr.update(visible=True), ""
    if u.get("role") != "admin":
        return "❌ Not an admin yet. Update your role in MongoDB Atlas.", gr.update(visible=False), gr.update(visible=True), ""
    token = new_session(username)
    return f"✅ Welcome {username}!", gr.update(visible=True), gr.update(visible=False), token

def gr_load_settings(token):
    if not is_admin(token):
        return "❌ Not authorized.", "", ""
    name  = settings_col.find_one({"key": "bot_name"})
    intro = settings_col.find_one({"key": "bot_intro"})
    return "✅ Loaded.", name["value"] if name else "", intro["value"] if intro else ""

def gr_save_settings(token, bot_name, bot_intro):
    if not is_admin(token):
        return "❌ Not authorized."
    settings_col.update_one({"key": "bot_name"},  {"$set": {"value": bot_name}},  upsert=True)
    settings_col.update_one({"key": "bot_intro"}, {"$set": {"value": bot_intro}}, upsert=True)
    return "✅ Settings saved!"

def gr_add_qa(token, question, answer):
    if not is_admin(token):
        return "❌ Not authorized.", gr_list_qa(token)
    if not question or not answer:
        return "❌ Both fields required.", gr_list_qa(token)
    context_col.insert_one({
        "q": question.strip(),
        "a": answer.strip(),
        "added": datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    })
    return "✅ Added!", gr_list_qa(token)

def gr_list_qa(token):
    if not is_admin(token):
        return "❌ Not authorized."
    items = list(context_col.find({}, {"q": 1, "a": 1, "added": 1}))
    if not items:
        return "_No context added yet._"
    lines = []
    for i in items:
        lines.append(f"**Q:** {i['q']}  \n**A:** {i['a']}  \n`ID: {str(i['_id'])}` — _{i.get('added','')}_\n\n---")
    return "\n".join(lines)

def gr_delete_qa(token, item_id):
    if not is_admin(token):
        return "❌ Not authorized.", gr_list_qa(token)
    from bson import ObjectId
    try:
        context_col.delete_one({"_id": ObjectId(item_id.strip())})
        return "✅ Deleted.", gr_list_qa(token)
    except:
        return "❌ Invalid ID.", gr_list_qa(token)

def gr_preview_prompt(token):
    if not is_admin(token):
        return "❌ Not authorized."
    return build_prompt()

with gr.Blocks(title="CampusFlow Admin", theme=gr.themes.Soft()) as gradio_app:
    token_state = gr.State("")
    gr.Markdown("# 🎓 CampusFlow AI — Admin Dashboard")

    with gr.Group(visible=True) as auth_box:
        gr.Markdown("### Login or Register")
        with gr.Tab("🔑 Login"):
            l_user = gr.Textbox(label="Username")
            l_pass = gr.Textbox(label="Password", type="password")
            l_btn  = gr.Button("Login", variant="primary")
            l_out  = gr.Textbox(label="", interactive=False)
        with gr.Tab("📝 Register"):
            r_user  = gr.Textbox(label="Username")
            r_email = gr.Textbox(label="Email (optional)")
            r_pass  = gr.Textbox(label="Password", type="password")
            r_btn   = gr.Button("Register", variant="primary")
            r_out   = gr.Textbox(label="", interactive=False)

    with gr.Group(visible=False) as admin_box:
        with gr.Tab("⚙️ Bot Settings"):
            gr.Markdown("Set the bot name and persona.")
            cfg_load     = gr.Button("Load Current Settings")
            cfg_out      = gr.Textbox(label="", interactive=False)
            cfg_name     = gr.Textbox(label="Bot Name", placeholder="CampusFlow AI")
            cfg_intro    = gr.Textbox(label="Bot Introduction", lines=4,
                            placeholder="You are CampusFlow AI, a helpful assistant for Bangladesh University students...")
            cfg_save     = gr.Button("💾 Save Settings", variant="primary")
            cfg_save_out = gr.Textbox(label="", interactive=False)

        with gr.Tab("📚 Context / Knowledge"):
            gr.Markdown("Add Q&A pairs. The bot uses these to answer student questions.")
            qa_q       = gr.Textbox(label="Question", placeholder="When does the Spring semester start?")
            qa_a       = gr.Textbox(label="Answer", lines=3, placeholder="The Spring semester starts on January 15.")
            qa_add     = gr.Button("➕ Add Q&A", variant="primary")
            qa_out     = gr.Textbox(label="", interactive=False)
            gr.Markdown("---")
            qa_refresh = gr.Button("🔄 Refresh List")
            qa_list    = gr.Markdown()
            gr.Markdown("**Delete entry by ID:**")
            qa_del_id  = gr.Textbox(label="Entry ID")
            qa_del_btn = gr.Button("🗑️ Delete", variant="stop")
            qa_del_out = gr.Textbox(label="", interactive=False)

        with gr.Tab("👁️ Preview Prompt"):
            gr.Markdown("See the full system prompt the bot currently uses.")
            prev_btn = gr.Button("🔍 Preview")
            prev_out = gr.Textbox(label="System Prompt", lines=20, interactive=False)

    l_btn.click(gr_login,    [l_user, l_pass],                    [l_out, admin_box, auth_box, token_state])
    r_btn.click(gr_register, [r_user, r_email, r_pass],           r_out)
    cfg_load.click(gr_load_settings, [token_state],               [cfg_out, cfg_name, cfg_intro])
    cfg_save.click(gr_save_settings, [token_state, cfg_name, cfg_intro], cfg_save_out)
    qa_add.click(gr_add_qa,          [token_state, qa_q, qa_a],   [qa_out, qa_list])
    qa_refresh.click(gr_list_qa,     [token_state],               qa_list)
    qa_del_btn.click(gr_delete_qa,   [token_state, qa_del_id],    [qa_del_out, qa_list])
    prev_btn.click(gr_preview_prompt,[token_state],               prev_out)

# ─────────────────────────────────────────────
# MOUNT
# ─────────────────────────────────────────────
app = gr.mount_gradio_app(api, gradio_app, path="/admin")