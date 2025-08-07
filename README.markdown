# Sinhala OCR Backend

🧠 A Django-based backend for the Sinhala OCR + Translation app, providing RESTful APIs for uploading images, extracting text using OCR, translating Sinhala text to English, and returning results with bounding boxes.

---

## 📁 Project Structure

```
sinhala-ocr/
├── app/                        # Main Django app
│   ├── admin.py                # Admin panel configuration
│   ├── models.py               # Database models
│   ├── serializers.py          # API serializers
│   ├── urls.py                 # API routing
│   ├── views.py                # API views
│   └── debug_output/           # Stores debug images with bounding boxes
│
├── media/                      # Stores uploaded and output images
│
├── ocr_backend/               # Django project configuration
│   ├── settings.py            # Project settings
│   ├── urls.py                # Project-level routing
│   └── wsgi.py                # WSGI entry point
│
├── ocr_ml_pipeline/           # ML logic for OCR and translation
│
├── db.sqlite3                 # SQLite database
├── docker-compose.yml         # Docker Compose configuration
├── Dockerfile                 # Docker image build instructions
├── entrypoint.sh              # Container startup script
├── manage.py                  # Django management script
└── requirements.txt           # Python dependencies
```

---

## 🚀 Features

- ✅ OCR text extraction from uploaded images.
- 🌍 Translation of Sinhala text to English.
- 📦 REST API for image upload and response with bounding boxes.
- 🐳 Dockerized for easy deployment.
- 🔐 Secure CORS setup for Android frontend integration.

---

## 🧪 API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/api/upload/` | Upload image for OCR & translation |
| GET | `/api/results/<id>/` | Retrieve OCR & translation result |

---

## ⚙️ Setup Instructions

### Prerequisites

- Python 3.9+ (for local development)
- Docker & Docker Compose (for containerized deployment)
- Git

### Local Setup

1. **Clone the Repository**

   ```bash
   git clone https://github.com/Gautam18k12/sinhala-ocr.git
   cd sinhala-ocr
   ```

2. **Create a Virtual Environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   ```

3. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Apply Migrations**

   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

5. **Run the Development Server**

   ```bash
   python manage.py runserver
   ```

   The server will be available at `http://127.0.0.1:8000`.

6. **Create .env File** (if applicable) Create a `.env` file in the project root with:

   ```
   DJANGO_SECRET_KEY=your_secret_key
   DEBUG=True
   ```

### 🐳 Docker Setup (Recommended)

1. **Build and Start Containers**

   ```bash
   docker-compose up --build
   ```

   This will:

   - Build the Django backend container
   - Apply migrations
   - Start the app at `http://localhost:8000`

2. **Stop Containers**

   ```bash
   docker-compose down
   ```

---

## 🧠 ML Pipeline

The OCR and translation logic is housed in the `ocr_ml_pipeline/` directory, which:

- Loads a pre-trained OCR model (e.g., Tesseract or custom model)
- Extracts text and bounding boxes from images
- Translates Sinhala text to English
- Stores results in SQLite

To enhance the pipeline, you can:

- Integrate advanced ML models
- Add external translation APIs (e.g., Google Translate, MarianMT)

---

## 📥 Example API Usage

### Upload Image

```bash
curl -X POST -F "image=@sample.jpg" http://localhost:8000/api/upload/
```

### Response

```json
{
  "ocr_text": "සිංහල පෙළ",
  "translated_text": "Sinhala text",
  "bounding_boxes": [
    {"text": "සිංහල", "x": 10, "y": 20, "w": 100, "h": 30}
  ],
  "debug_images": {
    "east_output": "http://localhost:8000/media/debug_output/east_output.jpg",
    "segmentation_output": "http://localhost:8000/media/debug_output/segmentation_output.jpg"
  }
}
```

---

## 📱 Android App Integration

- The Android app sends images to `/api/upload/`.
- Receives OCR text, translated text, and bounding boxes.
- Displays results on the app's result screen.

---

## 📄 License

This project is licensed under the MIT License.

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

Interested in improving the ML pipeline, adding language support, or integrating cloud OCR? Feel free to submit PRs or open issues!

---

## 📦 Delivery Checklist

- [x] Clean folder structure

- [x] Docker + API tested

- [x] Deployment commands documented

- [x] Debug image previews available

- [x] README includes setup and API usage instructions

- [x] Example curl request provided

---

## 