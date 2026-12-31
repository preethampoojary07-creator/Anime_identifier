# Anime_identifier

**Anime & Cartoon Universe – AI Identifier** is a modern, interactive Flask web application that identifies anime, cartoons, animated movies, animated series, characters, and animation styles from uploaded images using Google's Gemini AI (`gemini-3.5-flash-lite`).

## Features
- Drag-and-drop image upload (`JPG`, `JPEG`, `PNG`, `WEBP`, up to 12 MB) with preview, remove, and replace options.
- In-memory image processing with Pillow: validates real images, auto-corrects EXIF orientation, resizes to max 1024 px, and strips hidden metadata into a clean JPEG.
- Structured JSON identification via `google-genai` and Pydantic (preserving the exact 12 required base fields and keeping extra anime/character details under `additional_info`).
- Beautiful responsive dashboard with light/dark theme toggle, confidence badges, visible clues, alternative matches, character details, copy/TXT/JSON export, and session-only history.

## Windows Setup (CMD)
1. Create a virtual environment:
   ```cmd
   python -m venv .venv
   ```
2. Activate it:
   ```cmd
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the project root with your API key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```
5. Run the Flask app:
   ```cmd
   python app.py
   ```
6. Open `http://127.0.0.1:5000` in your browser.
