# Sinhala OCR Backend 🎯

A Django-based backend for Sinhala Optical Character Recognition (OCR) and translation, designed to process images of Sinhala text (e.g., stone inscriptions) and provide extracted text and translations via a RESTful API. The project is containerized using Docker for seamless deployment and integrates a custom machine learning pipeline for OCR.

---

## 🚀 Features

- 📸 Upload images for Sinhala text extraction.
- 🧠 Custom OCR model for accurate text detection.
- 🌍 Translation of extracted Sinhala text to English.
- 📦 RESTful API built with Django REST Framework.
- 🐳 Dockerized for easy setup and deployment.
- 💾 Persistent storage for uploaded images and debug outputs.
- 🔍 Debugging support with intermediate image outputs.

---

## 🧱 Tech Stack

- **Python**: 3.10+
- **Django**: 4.x
- **Django REST Framework**: For API development
- **SQLite**: Development database (switchable to PostgreSQL for production)
- **Docker & Docker Compose**: For containerization
- **OCR Pipeline**: Custom model (e.g., Tesseract or HuggingFace-based, cached in container)

---

## 📁 Folder Structure

```
sinhala-ocr/
├── app/                        # Core Django app
│   ├── admin.py                # Admin panel configuration
│   ├── models.py               # Database models
│   ├── serializers.py          # API serializers
│   ├── urls.py                 # API routing
│   ├── views.py                # API views
│   └── debug_output/           # Debug images with bounding boxes
│
├── media/                      # Uploaded and output image storage
│
├── ocr_backend/               # Django project configuration
│   ├── settings.py            # Project settings
│   ├── urls.py                # Project-level routing
│   └── wsgi.py                # WSGI entry point
│
├── ocr_ml_pipeline/           # OCR and translation logic
│
├── db.sqlite3                 # SQLite database (development)
├── Dockerfile                 # Docker image build instructions
├── docker-compose.yml         # Docker Compose orchestration
├── entrypoint.sh              # Container startup script
├── manage.py                  # Django management script
└── requirements.txt           # Python dependencies
```

---

## 🐳 Getting Started with Docker

### Prerequisites
- Docker and Docker Compose installed
- Git

### Setup Instructions

1. **Clone the Repository**

   ```bash
   git clone https://github.com/Gautam18k12/sinhala-ocr.git
   cd sinhala-ocr
   ```

2. **Build and Run Containers**

   ```bash
   docker-compose up --build
   ```

   This will:
   - Build the Django backend container
   - Mount code and HuggingFace cache volumes
   - Apply migrations
   - Start the server at `http://localhost:8000`

3. **Run Migrations (if needed)**

   ```bash
   docker exec -it django_ocr_backend python manage.py migrate
   ```

4. **Stop Containers**

   ```bash
   docker-compose down
   ```

---

## ⚙️ Local Setup (Non-Docker)

For development without Docker:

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

6. **Optional: Environment Variables**

   Create a `.env` file in the project root:

   ```
   DJANGO_SECRET_KEY=your_secret_key
   DEBUG=True
   ```

---

## 📬 API Usage

### Endpoint: `POST /api/upload/`

Upload an image for OCR and translation.

**Request:**

```bash
curl -X POST -F "image=@sample_image.jpg" http://localhost:8000/api/upload/
```

**Response:**

```json
{
  "ocr_text": "සුභ දවසක් ඔබට!",
  "translated_text": "Good day to you!",
  "bounding_boxes": [
    {"text": "සුභ", "x": 10, "y": 20, "w": 100, "h": 30}
  ],
  "debug_images": {
    "east_output": "http://localhost:8000/media/debug_output/east_output.jpg",
    "segmentation_output": "http://localhost:8000/media/debug_output/segmentation_output.jpg"
  }
}
```

### Endpoint: `GET /api/results/<id>/`

Retrieve OCR and translation results by ID.

**Request:**

```bash
curl http://localhost:8000/api/results/1/
```

**Response:** (Similar to above)

---

## 🔍 Debugging Tips

- **Debug Outputs**: Intermediate images with bounding boxes are stored in `/debug_output/`.
- **Uploaded Images**: Saved in `/media/`.
- **Logs**: Check Docker container logs with:

  ```bash
  docker logs django_ocr_backend
  ```

- **Test API**: Run tests inside the container:

  ```bash
  docker exec -it django_ocr_backend python manage.py test
  ```

---

## 🚚 Deployment Checklist

- [ ] Set `DEBUG=False` in `ocr_backend/settings.py`
- [ ] Replace SQLite with PostgreSQL or another production-grade database
- [ ] Use Nginx + Gunicorn for production deployment
- [ ] Configure persistent volumes for `/media/` and `/debug_output/`
- [ ] Secure API with authentication (e.g., Token or OAuth)
- [ ] Set up CORS for frontend integration (e.g., Android app)

---

## 📱 Android App Integration

- The Android app sends images to `/api/upload/`.
- Receives JSON response with OCR text, translated text, and bounding boxes.
- Displays results on the app's result screen.

---

## 🙌 Author

Developed by [Gautam Kumar](https://github.com/Gautam18k12)  
Repository: [https://github.com/Gautam18k12/sinhala-ocr](https://github.com/Gautam18k12/sinhala-ocr)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

Interested in enhancing the OCR pipeline, adding language support, or integrating cloud services? Submit PRs or open issues!

---

## 📦 Additional Resources

Want to extend the project? I can generate:

- **Dockerfile** or **entrypoint.sh** content
- **Celery setup** for background OCR processing
- **Cloud deployment guides** (e.g., AWS EC2, Railway)
- **Frontend integration details** for the Android app

Let me know your needs!