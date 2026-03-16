import os
import asyncio
from collections import defaultdict
from dotenv import load_dotenv
from functools import wraps
from telegram import Update
import base64
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from openai import AsyncOpenAI
import tiktoken
import httpx

# =============================
# CONFIG & INIT
# =============================

DEFAULT_MODEL = "gpt-4o-mini"

# price per 1K tokens (approx — adjust anytime)
MODEL_PRICES = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4.1-mini": {"input": 0.0004, "output": 0.0016},
}

MAX_RECENT_MESSAGES = 12
SUMMARIZE_TRIGGER = 20  # when history exceeds this → summarize

load_dotenv()

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# Load allowed users from .env
allowed_users_str = os.getenv("ALLOWED_USERS", "")
ALLOWED_USERS = [
    int(user_id.strip()) for user_id in allowed_users_str.split(",") if user_id.strip()
]

# =============================
# MEMORY STORAGE
# =============================

sessions = defaultdict(
    lambda: {
        "messages": [],
        "summary": "",
        "model": DEFAULT_MODEL,
        "tokens_in": 0,
        "tokens_out": 0,
    }
)

# tokenizer
enc = tiktoken.get_encoding("cl100k_base")

# =============================
# TOKEN COUNTING
# =============================


def count_tokens(messages):
    total = 0
    for m in messages:
        total += len(enc.encode(str(m["content"])))
    return total


def add_cost(user_id, usage):
    sessions[user_id]["tokens_in"] += usage.prompt_tokens
    sessions[user_id]["tokens_out"] += usage.completion_tokens


def calculate_cost(user_id):
    s = sessions[user_id]
    model = s["model"]

    price = MODEL_PRICES.get(model)
    if not price:
        return 0.0

    return (s["tokens_in"] / 1000) * price["input"] + (s["tokens_out"] / 1000) * price[
        "output"
    ]


# =============================
# UTILS
# =============================


def get_model(user_id):
    current_model = sessions[user_id]["model"]
    if not current_model:
        return DEFAULT_MODEL
    return current_model


async def process_chat_logic(update, context, user_text):
    """Common logic for both text and voice messages."""
    user_id = update.effective_user.id
    session = sessions[user_id]

    # 1. Add user message to history
    session["messages"].append({"role": "user", "content": user_text})

    # 2. Background memory compression
    await summarize_history(user_id)

    # 3. Get AI response and track usage
    reply, usage = await stream_reply(update, user_id)

    # 4. Add assistant response to history
    session["messages"].append({"role": "assistant", "content": reply})

    if usage:
        add_cost(user_id, usage)


def restricted(func):
    @wraps(func)
    async def wrapped(update, context, *args, **kwargs):
        user_id = update.effective_user.id
        if user_id not in ALLOWED_USERS:
            # print(f"Unauthorized access denied for {user_id}.")
            await update.message.reply_text(
                "🚫 You are not authorized to use this bot.\nBot admin needs to add your ID: "
                + str(user_id)
            )
            return  # Stop execution here
        return await func(update, context, *args, **kwargs)

    return wrapped


# =============================
# SMART SUMMARIZATION
# =============================


async def summarize_history(user_id):
    session = sessions[user_id]

    if len(session["messages"]) < SUMMARIZE_TRIGGER:
        return

    old_messages = session["messages"][:-MAX_RECENT_MESSAGES]

    if not old_messages:
        return

    prompt = [
        {
            "role": "system",
            "content": (
                "Summarize the conversation preserving facts, "
                "user preferences, decisions, and context."
            ),
        },
        {
            "role": "user",
            "content": str(old_messages),
        },
    ]

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=prompt,
    )

    summary_text = response.choices[0].message.content

    # merge summaries
    if session["summary"]:
        session["summary"] += "\n" + summary_text
    else:
        session["summary"] = summary_text

    # keep only recent messages
    session["messages"] = session["messages"][-MAX_RECENT_MESSAGES:]

    add_cost(user_id, response.usage)


# =============================
# BUILD CONTEXT
# =============================


def build_messages(user_id):
    session = sessions[user_id]

    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant inside Telegram.",
        }
    ]

    if session["summary"]:
        messages.append(
            {
                "role": "system",
                "content": f"Conversation summary:\n{session['summary']}",
            }
        )

    messages.extend(session["messages"])

    return messages


# =============================
# STREAM REPLY (ChatGPT typing)
# =============================


async def stream_reply(update, user_id):
    msg = await update.message.reply_text("…")
    full_text = ""
    usage = None

    stream = await client.chat.completions.create(
        model=get_model(user_id),
        messages=build_messages(user_id),
        stream=True,
        stream_options={"include_usage": True},  # Critical for tracking cost in streams
    )

    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            delta = chunk.choices[0].delta.content
            full_text += delta
            # Edit every 50 chars to avoid Telegram rate limits while staying responsive
            if len(full_text) % 50 == 0:
                await safe_edit(msg, full_text)

        if chunk.usage:
            usage = chunk.usage

    await safe_edit(msg, full_text)
    return full_text, usage


async def safe_edit(message, text):
    # Telegram 4096 limit protection
    if len(text) > 4096:
        text = text[-4096:]

    try:
        await message.edit_text(text)
    except:
        pass


# =============================
# COMMANDS
# =============================


@restricted
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    await update.message.reply_text(
        "🤖 *AI Bot Ready*\n\n"
        "/newchat – reset conversation\n"
        "/model – show current model or change it\n"
        "/cost – show token usage\n\n"
        "You can also send:\n"
        "📸 Photos\n"
        "🎤 Voice messages",
        parse_mode=ParseMode.MARKDOWN,
    )


@restricted
async def newchat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    sessions[user_id] = sessions[user_id].copy()
    sessions[user_id]["messages"] = []
    sessions[user_id]["summary"] = ""

    await update.message.reply_text("🧠 New chat started.")


# -----------------------
# MODEL MANAGEMENT
# -----------------------


@restricted
async def model(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    models_list = "\n".join(
        f"{m} (Input: ${d['input']}, Output: ${d['output']})"
        for m, d in MODEL_PRICES.items()
    )

    if not context.args:
        current = get_model(user_id)
        await update.message.reply_text(
            f"Current model: {current}\n\n"
            f"Available models:\n{models_list}\n\n"
            f"Change with:\n/model <name>"
        )
        return

    requested = context.args[0]
    if requested not in MODEL_PRICES:
        await update.message.reply_text(
            f"❌ Invalid model.\n\nAvailable models:\n{models_list}"
        )
        return

    sessions[user_id]["model"] = requested
    await update.message.reply_text(f"✅ Model set to {requested}")


# -----------------------
# COST CALCULATION
# -----------------------


@restricted
async def cost(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    cost = calculate_cost(user_id)

    s = sessions[user_id]

    await update.message.reply_text(
        f"💰 Usage\n\n"
        f"Input tokens: {s['tokens_in']}\n"
        f"Output tokens: {s['tokens_out']}\n"
        f"Estimated cost: ${cost:.5f}"
    )


# -----------------------
# PHOTO ANALYSIS
# -----------------------


@restricted
async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    photo_file = await update.message.photo[-1].get_file()
    # Download to memory instead of drive for speed
    image_bytes = await photo_file.download_as_bytearray()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    await update.message.chat.send_action(ChatAction.TYPING)

    response = await client.chat.completions.create(
        model=get_model(user_id),
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ],
    )

    reply = response.choices[0].message.content
    sessions[user_id]["messages"].append({"role": "user", "content": "[Sent an image]"})
    sessions[user_id]["messages"].append({"role": "assistant", "content": reply})

    add_cost(user_id, response.usage)
    await update.message.reply_text(reply)


# -----------------------
# VOICE MESSAGE
# -----------------------


@restricted
async def voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id

    voice_file = await update.message.voice.get_file()
    path = f"voice_{user_id}.ogg"
    await voice_file.download_to_drive(path)

    await update.message.chat.send_action(ChatAction.TYPING)

    with open(path, "rb") as f:
        transcript = await client.audio.transcriptions.create(model="whisper-1", file=f)

    os.remove(path)  # Clean up the file

    # Send a small confirmation so the user knows what was heard
    await update.message.reply_text(
        f"🎤 *Heard:* _{transcript.text}_", parse_mode=ParseMode.MARKDOWN
    )

    # Pass the transcribed text to the chat logic
    await process_chat_logic(update, context, transcript.text)


# -----------------------
# URL SUMMARIZATION
# -----------------------


@restricted
async def summarize_url(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    message = update.message

    # Extract the first URL from the message
    url = ""
    if message.entities:
        for entity in message.entities:
            if entity.type == "url":
                url = message.text[entity.offset : entity.offset + entity.length]
                break

    if not url:
        # This case is unlikely if the filter is correct, but good for safety
        await message.reply_text("I couldn't find a URL in your message.")
        return

    reply_msg = await message.reply_text("Reading URL and preparing summary...")
    reply_msg = await message.reply_text("Reading URL...")

    try:
        # Use Jina Reader to get page content
        jina_url = f"https://r.jina.ai/{url}"
        async with httpx.AsyncClient() as http_client:
            response = await http_client.get(jina_url, timeout=30.0)
            response.raise_for_status()  # Raise an exception for bad status codes
            page_content = response.text

    except httpx.RequestError as e:
        await reply_msg.edit_text(
            f"❌ Failed to fetch content from the URL.\nError: {e}"
        )
        return
    except Exception as e:
        await reply_msg.edit_text(
            f"❌ An unexpected error occurred while reading the URL.\nError: {e}"
        )
        return

    # Now, summarize with OpenAI
    try:
        await update.message.chat.send_action(ChatAction.TYPING)

        prompt = [
            {
                "role": "system",
                "content": "You are a summarization expert. Summarize the following content from a webpage concisely.",
            },
            {"role": "user", "content": page_content},
            {
                "role": "system",
                "content": "You are a helpful assistant. You have been provided with the content of a webpage. If the user asks a specific question in their message, answer it using the webpage content. If the user provided no specific instruction or just sent the URL, provide a concise summary of the content.",
            },
            {
                "role": "user",
                "content": f"User Message: {message.text}\n\nWebpage Content:\n{page_content}",
            },
        ]

        # Stream the summary for better UX
        full_summary = ""
        usage = None
        stream = await client.chat.completions.create(
            model=get_model(user_id),
            messages=prompt,
            stream=True,
            stream_options={"include_usage": True},
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                full_summary += delta
                if len(full_summary) % 50 == 0:
                    await safe_edit(reply_msg, full_summary)
            if chunk.usage:
                usage = chunk.usage

        await safe_edit(reply_msg, full_summary)

        sessions[user_id]["messages"].append(
            {"role": "user", "content": f"[Summarized URL: {url}]"}
        )
        sessions[user_id]["messages"].append({"role": "user", "content": message.text})
        sessions[user_id]["messages"].append(
            {"role": "assistant", "content": full_summary}
        )
        if usage:
            add_cost(user_id, usage)
    except Exception as e:
        await reply_msg.edit_text(f"❌ Failed to generate summary.\nError: {e}")


# =============================
# CHAT HANDLER
# =============================


@restricted
async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await process_chat_logic(update, context, update.message.text)


# =============================
# MAIN
# =============================


def main():
    app = Application.builder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("newchat", newchat))
    app.add_handler(CommandHandler("model", model))
    app.add_handler(CommandHandler("cost", cost))

    app.add_handler(MessageHandler(filters.PHOTO, photo))
    app.add_handler(MessageHandler(filters.VOICE, voice))
    # New handler for URLs (must be before the generic text handler)
    app.add_handler(
        MessageHandler(
            filters.Entity("url") & filters.TEXT & ~filters.COMMAND, summarize_url
        )
    )
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, chat))

    print("Bot running...")
    app.run_polling()


if __name__ == "__main__":
    main()
