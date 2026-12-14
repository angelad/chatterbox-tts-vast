import inspect
import io
import os
import re
import threading
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REF_DIR = os.path.join(BASE_DIR, 'refs')

VOICE_PROFILES = {
    'shiro': {'ref': os.path.join(REF_DIR, 'shiro-es.wav'), 'lang': 'es', 'exaggeration': 0.55, 'cfg_weight': 0.50},
    'shiro-es': {'ref': os.path.join(REF_DIR, 'shiro-es.wav'), 'lang': 'es', 'exaggeration': 0.55, 'cfg_weight': 0.50},
    'shiro-whisper': {'ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.42, 'cfg_weight': 0.35},
    'whisper': {'ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.42, 'cfg_weight': 0.35},
    'orphie': {'ref': os.path.join(REF_DIR, 'orphie-es.wav'), 'lang': 'es', 'exaggeration': 0.55, 'cfg_weight': 0.50},
    'orphie-es': {'ref': os.path.join(REF_DIR, 'orphie-es.wav'), 'lang': 'es', 'exaggeration': 0.55, 'cfg_weight': 0.50},
    'orphie-whisper': {'ref': os.path.join(REF_DIR, 'orphie-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.42, 'cfg_weight': 0.35},
    'narrator': {'ref': os.path.join(REF_DIR, 'narrator-es.wav'), 'lang': 'es', 'exaggeration': 0.45, 'cfg_weight': 0.50},
    'narrator-es': {'ref': os.path.join(REF_DIR, 'narrator-es.wav'), 'lang': 'es', 'exaggeration': 0.45, 'cfg_weight': 0.50},
    'shiro-en': {'ref': os.path.join(REF_DIR, 'shiro-en.wav'), 'lang': 'en', 'exaggeration': 0.55, 'cfg_weight': 0.50},
    'shiro-whisper-en': {'ref': os.path.join(REF_DIR, 'shiro-whisper-en.wav'), 'lang': 'en', 'exaggeration': 0.42, 'cfg_weight': 0.35},
}

WHISPER_PAIR = {
    'shiro': 'shiro-whisper',
    'shiro-es': 'shiro-whisper',
    'orphie': 'orphie-whisper',
    'orphie-es': 'orphie-whisper',
    'shiro-en': 'shiro-whisper-en',
}

WHISPER_TRIGGER_TAGS = {
    'susurro', 'susurrando', 'suave', 'tímida', 'timida',
    'whispering', 'whispers', 'soft',
}

EMOTION_PARAMS = {
    'emocionada': (0.85, 0.45),
    'excited': (0.85, 0.45),
    'feliz': (0.75, 0.50),
    'happy': (0.75, 0.50),
    'coqueta': (0.72, 0.42),
    'risita': (0.80, 0.45),
    'giggles': (0.80, 0.45),
    'ríe': (0.82, 0.45),
    'rie': (0.82, 0.45),
    'laughs': (0.82, 0.45),
    'carcajada': (0.85, 0.45),
    'chuckles': (0.72, 0.45),
    'nerviosa': (0.68, 0.38),
    'nervioso': (0.68, 0.38),
    'nervous': (0.68, 0.38),
    'jadea': (0.85, 0.35),
    'gasps': (0.85, 0.35),
    'agitada': (0.85, 0.35),
    'temblando': (0.75, 0.35),
    'trembling': (0.75, 0.35),
    'sorprendida': (0.78, 0.45),
    'surprised': (0.78, 0.45),
    'sarcástica': (0.65, 0.45),
    'sarcastica': (0.65, 0.45),
    'sarcastic': (0.65, 0.45),
    'triste': (0.65, 0.35),
    'sad': (0.65, 0.35),
    'llorando': (0.72, 0.32),
    'crying': (0.72, 0.32),
    'suspira': (0.50, 0.38),
    'sighs': (0.50, 0.38),
    'susurro': (0.42, 0.35),
    'susurrando': (0.42, 0.35),
    'whispering': (0.42, 0.35),
    'whispers': (0.42, 0.35),
    'suave': (0.45, 0.38),
    'soft': (0.45, 0.38),
    'tímida': (0.48, 0.38),
    'timida': (0.48, 0.38),
}

app = FastAPI(title='Chatterbox Multilingual TTS Worker')
_lock = threading.Lock()
_model = None


def get_model():
    global _model
    if _model is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        sig = inspect.signature(ChatterboxMultilingualTTS.from_pretrained)
        kwargs = {'device': device}
        t3_env = os.environ.get('CHATTERBOX_T3_MODEL', '').strip()
        if t3_env and 't3_model' in sig.parameters:
            kwargs['t3_model'] = t3_env
        _model = ChatterboxMultilingualTTS.from_pretrained(**kwargs)
    return _model


def resolve_language(explicit_lang: Optional[str], profile_lang: str) -> str:
    if explicit_lang:
        norm = explicit_lang.strip().lower()
        if norm in ('spanish', 'es', 'español', 'espanol'):
            return 'es'
        if norm in ('english', 'en', 'inglés', 'ingles'):
            return 'en'
    return profile_lang or 'es'


def extract_emotion_params(text: str, default_exag: float, default_cfg: float) -> tuple[str, list[str], float, float]:
    tags: list[str] = []

    def _repl(match):
        tag = match.group(1).strip().lower()
        if tag:
            tags.append(tag)
        return ''

    cleaned = re.sub(r'\[([^\]]{1,40})\]', _repl, text or '')
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    exag = default_exag
    cfg = default_cfg
    for tag in tags:
        if tag in EMOTION_PARAMS:
            exag, cfg = EMOTION_PARAMS[tag]
            break
    return cleaned, tags, exag, cfg


def split_narration_dialogue(text: str) -> list[tuple[bool, str]]:
    """Split *whispered narration* and spoken dialogue into ordered segments."""
    raw_parts = re.split(r'(\*[^*]+\*)', text or '')
    segments: list[tuple[bool, str]] = []
    for part in raw_parts:
        s = part.strip()
        if not s:
            continue
        is_whisper = s.startswith('*') and s.endswith('*') and len(s) >= 2
        if is_whisper:
            s = s[1:-1].strip()
        else:
            s = s.strip('"\u201c\u201d\u00ab\u00bb').strip()
        s = re.sub(r'\*+', '', s).strip()
        if not s or not re.search(r'[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]', s):
            continue
        if segments and segments[-1][0] == is_whisper:
            segments[-1] = (is_whisper, f'{segments[-1][1]} {s}')
        else:
            segments.append((is_whisper, s))
    if len(segments) > 4:
        head = segments[:3]
        tail_is_whisper = segments[3][0]
        tail_text = ' '.join(seg[1] for seg in segments[3:])
        head.append((tail_is_whisper, tail_text))
        segments = head
    return segments


class SpeechRequest(BaseModel):
    input: str
    voice: str = 'shiro'
    instructions: Optional[str] = None
    language: Optional[str] = None
    speed: Optional[float] = 1.0
    response_format: Optional[str] = 'wav'


@app.on_event('startup')
def warmup():
    get_model()
    print('Chatterbox-TTS ready', flush=True)


@app.get('/health')
def health():
    return {'ok': True, 'engine': 'chatterbox-multilingual', 'profiles': list(VOICE_PROFILES.keys())}


def _to_numpy_wav(wav_tensor) -> np.ndarray:
    if isinstance(wav_tensor, torch.Tensor):
        return wav_tensor.detach().float().cpu().squeeze().numpy().astype(np.float32)
    return np.asarray(wav_tensor, dtype=np.float32).squeeze()


@app.post('/v1/audio/speech')
def synthesize(req: SpeechRequest):
    voice_key = (req.voice or 'shiro').strip().lower()
    if voice_key not in VOICE_PROFILES:
        voice_key = 'shiro'

    whisper_key = WHISPER_PAIR.get(voice_key)
    raw_input = req.input or ''

    if whisper_key and '*' in raw_input:
        segments = split_narration_dialogue(raw_input)
    else:
        segments = [(False, raw_input.strip('"\u201c\u201d\u00ab\u00bb').strip())]

    chunks: list[np.ndarray] = []
    out_sr = 24000

    with _lock, torch.inference_mode():
        model = get_model()
        out_sr = int(getattr(model, 'sr', 24000))
        for is_whisper, seg_text in segments:
            seg_profile_key = whisper_key if (is_whisper and whisper_key) else voice_key
            seg_profile = VOICE_PROFILES[seg_profile_key]
            cleaned_seg, tags, exag, cfg = extract_emotion_params(
                seg_text,
                seg_profile['exaggeration'],
                seg_profile['cfg_weight'],
            )
            if not cleaned_seg:
                continue

            if not is_whisper and whisper_key and any(t in WHISPER_TRIGGER_TAGS for t in tags):
                seg_profile = VOICE_PROFILES[whisper_key]

            lang = resolve_language(req.language, seg_profile['lang'])
            ref_path = seg_profile['ref'] if os.path.exists(seg_profile['ref']) else None

            wav_tensor = model.generate(
                text=cleaned_seg,
                language_id=lang,
                audio_prompt_path=ref_path,
                exaggeration=exag,
                cfg_weight=cfg,
            )
            if chunks:
                chunks.append(np.zeros(int(out_sr * 0.20), dtype=np.float32))
            chunks.append(_to_numpy_wav(wav_tensor))

    if not chunks:
        raise HTTPException(status_code=400, detail='Empty input text')

    final_wav = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    buf = io.BytesIO()
    sf.write(buf, final_wav, out_sr, format='WAV')
    return Response(content=buf.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    port = int(os.environ.get('MODEL_PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level='info')
