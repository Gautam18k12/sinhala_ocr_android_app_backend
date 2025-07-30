import os
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from django.core.files.storage import default_storage

from .serializers import ImageUploadSerializer
from ocr_ml_pipeline.pipeline import run_pipeline

class OCRAPIView(APIView):
    def post(self, request):
        serializer = ImageUploadSerializer(data=request.data)
        if serializer.is_valid():
            image = serializer.validated_data['image']

            # Save uploaded image to MEDIA_ROOT/uploads/
            upload_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
            os.makedirs(upload_dir, exist_ok=True)

            image_path = os.path.join(upload_dir, image.name)
            with default_storage.open(image_path, 'wb+') as f:
                for chunk in image.chunks():
                    f.write(chunk)

            try:
                # Run OCR pipeline
                result = run_pipeline(image_path)

                # Prepare URLs for output images
                debug_base_url = os.path.join(settings.MEDIA_URL, "debug_output")
                result["debug_images"] = {
                    "east_output": request.build_absolute_uri(
                        os.path.join(debug_base_url, "east_output.jpg")
                    ),
                    "segmentation_output": request.build_absolute_uri(
                        os.path.join(debug_base_url, "segmentation_output.jpg")
                    ),
                }

                return Response({"result": result}, status=status.HTTP_200_OK)

            except Exception as e:
                return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
