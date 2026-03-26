VoiceWeaver – Emotional AI Audiobook System

Overview:
VoiceWeaver is an AI-based system that converts PDF storybooks into emotionally expressive audiobooks using emotion-aware text-to-speech and dynamic voice modulation.

Features
- PDF upload and automatic sentence extraction  
- 28-class emotion detection using fine-tuned DistilBERT  
- Emotion-based voice modulation (pitch, speed, gain, and effects)  
- Real-time word highlighting during playback  
- Playback speed control (0.5x – 2.0x)  
- Fully offline capable after initial model download  
- FastAPI backend integrated with Flutter frontend  

Architecture
The system follows a modular pipeline architecture:

-   PDF Processing Layer:   Extracts and segments text from uploaded documents  
-   Emotion Inference Layer:   Uses DistilBERT to classify emotions for each segment  
-   Audio Generation Layer:   Applies dynamic voice modulation and generates speech  
-   Backend API Layer:   FastAPI handles request processing and pipeline orchestration  
-   Frontend Layer:   Flutter app for user interaction, playback, and visualization  

This architecture ensures efficient data flow and real-time synchronization between text and generated audio.

Workflow
1. User uploads a PDF file  
2. Text is extracted and split into segments  
3. Emotion is predicted for each segment  
4. Voice modulation is dynamically applied  
5. Audio is generated and synchronized with text playback  

Evaluation Metrics
- Micro F1 Score: 0.6185  
- Exact Match Accuracy: 0.554  
- Non-neutral emotion triggering rate: 87.6%  

Tech Stack
  Backend:  
- Python 3.10  
- DistilBERT (Hugging Face Transformers)  
- FastAPI + Uvicorn  
- gTTS, pydub, librosa, NLTK  

Frontend:  
- Flutter (Dart)  
- audioplayers, file_picker, http  

Run Locally
```bash
pip install -r requirements.txt
uvicorn app:app --reload