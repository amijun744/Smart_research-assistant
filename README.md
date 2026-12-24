# Smart Research Assistant

A local-first, browser-based document summarizer built with HTML, CSS, JavaScript and Transformers.js. It does not require Ollama, Python, a paid API key, or a custom backend.

## Features

- Summarize pasted text and text-based PDF, DOCX and TXT files.
- Short, medium and detailed summary settings.
- Extractive key-point selection and simple keyword frequency extraction.
- Optional question answering using a second browser model.
- Export the results as a TXT file.
- Save a small recent-analysis history in browser LocalStorage.
- The document text is processed in the browser; it is not sent to your own server.

## Requirements

- Windows, macOS or Linux.
- Node.js 20 or newer (Node.js 24 is suitable).
- A modern browser such as Chrome or Edge.
- Internet access for installing dependencies and downloading the models the first time.
- Enough RAM for browser-based inference. A small quantized model can still be demanding; performance depends on your computer.

## Run on Windows

1. Install Node.js from https://nodejs.org/ if it is not already installed.
2. Extract this ZIP file.
3. Open the extracted `smart-research-assistant` folder in VS Code.
4. In VS Code, select **Terminal → New Terminal**.
5. Run:

   ```bash
   npm install
   ```

6. Then run:

   ```bash
   npm run dev
   ```

7. Open the local URL printed in the terminal, usually `http://localhost:5173`.

Keep the terminal running while using the development server.

## Build the production website

Run:

```bash
npm run build
```

Vite creates the production site in the `dist` folder. You can deploy the contents of `dist` to a static host such as GitHub Pages or Netlify. For GitHub Pages project sites, configure Vite's `base` option in `vite.config.js` to match the repository path before building.

## AI models

The starter uses these public Hugging Face model IDs:

- Summarization: `Xenova/distilbart-cnn-6-6`
- Question answering: `Xenova/distilbert-base-cased-distilled-squad`

The models are downloaded by Transformers.js from Hugging Face on first use and may be cached by the browser. A first download needs internet access. Browser caching is not a permanent offline guarantee. For dependable offline use, host or bundle all required model files and dependencies locally and test with the browser offline.

## Important limitations

- Scanned PDFs are images, so this version cannot read them without OCR. It currently reports when no selectable text is found.
- Question answering uses only the first 3,500 characters of the document in this starter version. It is not yet a retrieval-augmented system for long documents.
- The key-point and keyword functions are lightweight text-processing methods, not separate generative AI models.
- Model output may be inaccurate. Verify important facts against the original source.
- The first model download can be large and inference can be slow on computers without suitable hardware acceleration.
- Do not treat this starter as a secure document vault. LocalStorage stores only a short summary history, not uploaded documents.

## Project structure

```text
smart-research-assistant/
├── index.html
├── package.json
├── README.md
└── src/
    ├── main.js
    └── style.css
```
