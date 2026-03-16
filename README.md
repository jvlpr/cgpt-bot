# cgpt-bot

An AI bot mainly using OpenAI API.

## Installation

1. Clone the repository.
2. Install the required Python dependencies:

```bash
pip install python-telegram-bot openai python-dotenv tiktoken httpx
```

## Configuration

Create a .env file in the root directory defining the environment variables needed for the code to work.

Example .env file:

```env
# Your OpenAI API Key
OPENAI_API_KEY=sk-proj-1234...
# Your Telegram Bot Token
TELEGRAM_BOT_TOKEN=123456:ABC-Def...
# Comma-separated list of allowed Telegram User IDs
ALLOWED_USERS=12345678,87654321
```

## Running the Project

Once dependencies are installed and the configuration is set, run the bot using:

```bash
python bot_main.py
```

## Features & Commands

### Features

- Smart Conversation: The bot remembers context and automatically summarizes previous messages when history exceeds a certain limit.
- Voice Interaction: Send voice notes; the bot transcribes them (via Whisper) and responds to the content.
- Image Analysis: Send photos to ask questions about them (via GPT Vision).
- Web Reader: Send a URL to get a summary or ask questions about the page content (via Jina Reader).
- Cost Tracking: Keeps track of session tokens and estimates API costs.

### Bot Commands

- /start — Initialize the bot and view the welcome menu.
- /newchat — Forget previous context and start a fresh conversation.
- /model — View the current active model.
- /model \<name> — Switch models (e.g., /model gpt-4o).
- /cost — Show current session token usage and estimated cost.

## Development

### Code Formatting

First, press Ctrl + Shift + P (or Cmd + Shift + P) and type "Open User Settings (JSON)".

```json
{
  // Use a dedicated Python formatter for .py files
  "[python]": {
    "editor.defaultFormatter": "ms-python.black-formatter",
    "editor.formatOnSave": true
  }
}
```

And then install the Extension. For the JSON above to work, make sure you have the official Black Formatter extension installed from the VS Code Marketplace.

- Click the Extensions icon on the left sidebar (or Ctrl + Shift + X).
- Search for "Black Formatter" (published by Microsoft).
- Click Install.
