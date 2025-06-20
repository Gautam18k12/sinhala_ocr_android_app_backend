from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# Primary translator: mt5 (fine-tuned)
primary_translator = pipeline(
    "translation",
    model="thilina/mt5-sinhalese-english",
    tokenizer="thilina/mt5-sinhalese-english"
)

# Fallback translator: SMaLL-100 (multilingual distilled M2M-100)
fallback_tokenizer = AutoTokenizer.from_pretrained("alirezamsh/small100")
fallback_model = AutoModelForSeq2SeqLM.from_pretrained("alirezamsh/small100")

def complete_text(text):
    # Placeholder for text completion if needed
    return text

def translate_with_fallback(text):
    try:
        return primary_translator(text, max_length=256)[0]['translation_text']
    except Exception:
        try:
            encoded = fallback_tokenizer(text, return_tensors="pt", padding=True)
            generated = fallback_model.generate(
                **encoded,
                forced_bos_token_id=fallback_tokenizer.get_lang_id("en")
            )
            return fallback_tokenizer.decode(generated[0], skip_special_tokens=True)
        except Exception as e:
            return f"Translation failed: {e}"
