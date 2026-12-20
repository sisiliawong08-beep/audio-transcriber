
import streamlit as st
import openai-whisper
import tempfile
import os

st.set_page_config(
    page_title="Audio Transcriber",
    page_icon="🎙️"
)

st.title("🎙️ Audio Transcriber")
st.write("Upload an audio file and convert it into text using OpenAI Whisper.")

# Upload audio
uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=["mp3", "wav", "m4a", "ogg", "flac"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Transcribe Audio"):

        temp_path = None

        try:
            with st.spinner("Loading Whisper model..."):
                model = whisper.load_model("base")

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1]
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            with st.spinner("Transcribing audio... Please wait."):

                result = model.transcribe(
                    temp_path,
                    task="transcribe"
                )

            text = result["text"]

            st.success("Transcription completed!")

            st.subheader("Transcription")
            st.write(text)

            st.download_button(
                label="Download Transcription",
                data=text,
                file_name="transcription.txt",
                mime="text/plain"
            )

        except Exception as e:
            st.error(f"Error: {e}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
