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
    # Varied real human Spanish female voices (dialogue + intimate *narration* pairs)
    'shiro': {'ref': os.path.join(REF_DIR, 'shiro-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'shiro-es': {'ref': os.path.join(REF_DIR, 'shiro-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'shiro-whisper': {'ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},
    'whisper': {'ref': os.path.join(REF_DIR, 'shiro-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},

    'orphie': {'ref': os.path.join(REF_DIR, 'orphie-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'orphie-es': {'ref': os.path.join(REF_DIR, 'orphie-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'orphie-whisper': {'ref': os.path.join(REF_DIR, 'orphie-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},

    'luna': {'ref': os.path.join(REF_DIR, 'luna-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'luna-es': {'ref': os.path.join(REF_DIR, 'luna-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'luna-whisper': {'ref': os.path.join(REF_DIR, 'luna-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},

    'sofia': {'ref': os.path.join(REF_DIR, 'sofia-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'sofia-es': {'ref': os.path.join(REF_DIR, 'sofia-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'sofia-whisper': {'ref': os.path.join(REF_DIR, 'sofia-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},

    # Expressive Seed Audio 1.5 voice with multi-emotion reference states
    'stokie': {
        'ref': os.path.join(REF_DIR, 'stokie-es.wav'),
        'intense_ref': os.path.join(REF_DIR, 'stokie-intense-es.wav'),
        'playful_ref': os.path.join(REF_DIR, 'stokie-playful-es.wav'),
        'shout_ref': os.path.join(REF_DIR, 'stokie-shout-es.wav'),
        'lang': 'es',
        'exaggeration': 0.58,
        'cfg_weight': 0.15,
    },
    'stokie-es': {
        'ref': os.path.join(REF_DIR, 'stokie-es.wav'),
        'intense_ref': os.path.join(REF_DIR, 'stokie-intense-es.wav'),
        'playful_ref': os.path.join(REF_DIR, 'stokie-playful-es.wav'),
        'shout_ref': os.path.join(REF_DIR, 'stokie-shout-es.wav'),
        'lang': 'es',
        'exaggeration': 0.58,
        'cfg_weight': 0.15,
    },
    'stokie-whisper': {'ref': os.path.join(REF_DIR, 'stokie-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},

    # Warm Mexican Seed-TTS 3.0 female voice
    'valeria': {'ref': os.path.join(REF_DIR, 'valeria-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'valeria-es': {'ref': os.path.join(REF_DIR, 'valeria-es.wav'), 'lang': 'es', 'exaggeration': 0.58, 'cfg_weight': 0.15},
    'valeria-whisper': {'ref': os.path.join(REF_DIR, 'valeria-whisper-es.wav'), 'lang': 'es', 'exaggeration': 0.34, 'cfg_weight': 0.12},

    # Warm deep male Spanish audiobook narrator
    'narrator': {'ref': os.path.join(REF_DIR, 'narrator-es.wav'), 'lang': 'es', 'exaggeration': 0.46, 'cfg_weight': 0.15},
    'narrator-es': {'ref': os.path.join(REF_DIR, 'narrator-es.wav'), 'lang': 'es', 'exaggeration': 0.46, 'cfg_weight': 0.15},

    # English Expressive & Real Whisper voices (Expresso)
    'shiro-en': {'ref': os.path.join(REF_DIR, 'shiro-en.wav'), 'lang': 'en', 'exaggeration': 0.58, 'cfg_weight': 0.38},
    'shiro-whisper-en': {'ref': os.path.join(REF_DIR, 'shiro-whisper-en.wav'), 'lang': 'en', 'exaggeration': 0.36, 'cfg_weight': 0.30},
    'orphie-en': {'ref': os.path.join(REF_DIR, 'orphie-en.wav'), 'lang': 'en', 'exaggeration': 0.58, 'cfg_weight': 0.38},
    'orphie-whisper-en': {'ref': os.path.join(REF_DIR, 'orphie-whisper-en.wav'), 'lang': 'en', 'exaggeration': 0.36, 'cfg_weight': 0.30},
    'narrator-en': {'ref': os.path.join(REF_DIR, 'narrator-en.wav'), 'lang': 'en', 'exaggeration': 0.45, 'cfg_weight': 0.38},
}

WHISPER_PAIR = {
    'shiro': 'shiro-whisper',
    'shiro-es': 'shiro-whisper',
    'orphie': 'orphie-whisper',
    'orphie-es': 'orphie-whisper',
    'luna': 'luna-whisper',
    'luna-es': 'luna-whisper',
    'sofia': 'sofia-whisper',
    'sofia-es': 'sofia-whisper',
    'stokie': 'stokie-whisper',
    'stokie-es': 'stokie-whisper',
    'valeria': 'valeria-whisper',
    'valeria-es': 'valeria-whisper',
    'shiro-en': 'shiro-whisper-en',
    'orphie-en': 'orphie-whisper-en',
}

WHISPER_TRIGGER_TAGS = {
    'susurro', 'susurrando', 'suave', 'tímida', 'timida',
    'whispering', 'whispers', 'soft',
}

INTENSE_TRIGGER_TAGS = {
    'jadea', 'jadeo', 'jadeando', 'gime', 'gemido', 'gemidos', 'suplica', 'intensa',
    'temblando', 'sorprendida', 'llorando', 'nerviosa', 'nervioso',
    'gasps', 'panting', 'moans', 'moaning', 'trembling', 'crying', 'surprised', 'nervous',
}

SHOUT_TRIGGER_TAGS = {
    'grita', 'grito', 'gritando', 'enojada', 'enojado', 'furiosa', 'asustada',
    'shouting', 'screaming', 'yelling', 'angry',
}

PLAYFUL_TRIGGER_TAGS = {
    'risita', 'ríe', 'rie', 'carcajada', 'coqueta', 'emocionada', 'feliz',
    'giggles', 'laughs', 'chuckles', 'excited', 'happy',
}

# (exaggeration, cfg_weight_es) — keep Spanish cfg_weight strictly 0.12-0.20 to prevent English accent bleed
EMOTION_PARAMS = {
    'emocionada': (0.85, 0.18),
    'excited': (0.85, 0.18),
    'feliz': (0.76, 0.18),
    'happy': (0.76, 0.18),
    'coqueta': (0.74, 0.16),
    'risita': (0.80, 0.18),
    'giggles': (0.80, 0.18),
    'ríe': (0.82, 0.18),
    'rie': (0.82, 0.18),
    'laughs': (0.82, 0.18),
    'carcajada': (0.85, 0.18),
    'chuckles': (0.72, 0.16),
    'nerviosa': (0.68, 0.14),
    'nervioso': (0.68, 0.14),
    'nervous': (0.68, 0.14),
    'jadea': (0.85, 0.14),
    'gasps': (0.85, 0.14),
    'agitada': (0.85, 0.14),
    'jadeo': (0.86, 0.14),
    'jadeando': (0.86, 0.14),
    'panting': (0.86, 0.14),
    'gime': (0.86, 0.14),
    'gemido': (0.86, 0.14),
    'gemidos': (0.86, 0.14),
    'moans': (0.86, 0.14),
    'moaning': (0.86, 0.14),
    'suplica': (0.86, 0.14),
    'intensa': (0.86, 0.14),
    'grita': (0.90, 0.16),
    'grito': (0.90, 0.16),
    'gritando': (0.90, 0.16),
    'shouting': (0.90, 0.16),
    'screaming': (0.90, 0.16),
    'yelling': (0.90, 0.16),
    'enojada': (0.90, 0.16),
    'enojado': (0.90, 0.16),
    'furiosa': (0.90, 0.16),
    'asustada': (0.90, 0.16),
    'angry': (0.90, 0.16),
    'temblando': (0.76, 0.14),
    'trembling': (0.76, 0.14),
    'sorprendida': (0.78, 0.18),
    'surprised': (0.78, 0.18),
    'sarcástica': (0.66, 0.16),
    'sarcastica': (0.66, 0.16),
    'sarcastic': (0.66, 0.16),
    'triste': (0.65, 0.14),
    'sad': (0.65, 0.14),
    'llorando': (0.72, 0.13),
    'crying': (0.72, 0.13),
    'suspira': (0.50, 0.14),
    'sighs': (0.50, 0.14),
    'susurro': (0.34, 0.12),
    'susurrando': (0.34, 0.12),
    'whispering': (0.34, 0.12),
    'whispers': (0.34, 0.12),
    'suave': (0.35, 0.12),
    'soft': (0.35, 0.12),
    'tímida': (0.42, 0.13),
    'timida': (0.42, 0.13),
}

app = FastAPI(title='Chatterbox Multilingual TTS Worker')
_lock = threading.Lock()
_model = None
_conds_cache: dict = {}
_use_bf16 = torch.cuda.is_available() and hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported()


def get_model():
    global _model
    if _model is None:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision('high')
            except Exception:
                pass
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


def extract_emotion_params(text: str, default_exag: float, default_cfg: float, lang: str = 'es') -> tuple[str, list[str], float, float]:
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
            exag, cfg_es = EMOTION_PARAMS[tag]
            cfg = cfg_es if lang != 'en' else min(0.42, cfg_es + 0.20)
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


def select_reference_path(seg_profile: dict, tags: list[str], is_whisper: bool) -> Optional[str]:
    if not is_whisper:
        if 'shout_ref' in seg_profile and any(t in SHOUT_TRIGGER_TAGS for t in tags):
            cand = seg_profile['shout_ref']
            if cand and os.path.exists(cand):
                return cand
        if 'intense_ref' in seg_profile and any(t in INTENSE_TRIGGER_TAGS for t in tags):
            cand = seg_profile['intense_ref']
            if cand and os.path.exists(cand):
                return cand
        if 'playful_ref' in seg_profile and any(t in PLAYFUL_TRIGGER_TAGS for t in tags):
            cand = seg_profile['playful_ref']
            if cand and os.path.exists(cand):
                return cand
    ref_path = seg_profile.get('ref')
    return ref_path if (ref_path and os.path.exists(ref_path)) else None


def _fade_edges(wav: np.ndarray, sr: int, ms: float = 10.0) -> np.ndarray:
    n = min(int(sr * ms / 1000.0), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def apply_intimate_narration_fx(wav: np.ndarray, sr: int) -> np.ndarray:
    """Create clear Option B contrast for *narration*: warm close-mic softness & -4.2 dB level."""
    if len(wav) == 0:
        return wav.astype(np.float32)
    x = wav.astype(np.float32) - float(np.mean(wav))
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))
    spec = np.fft.rfft(x)
    h_lp = 1.0 / np.sqrt(1.0 + (freqs / 4200.0) ** 2)
    h_bass = 1.0 / np.sqrt(1.0 + (freqs / 260.0) ** 4)
    # 55% wet warm low-pass + 45% dry + 12% warm bass body
    h_total = (0.45 + 0.55 * h_lp + 0.12 * h_bass).astype(np.float32)
    y = np.fft.irfft(spec * h_total, n=n).astype(np.float32)
    y = y - float(np.mean(y))
    peak0 = max(float(np.max(np.abs(y))), 1e-6)
    y = np.tanh((y / peak0) * 1.25).astype(np.float32)
    y = y - float(np.mean(y))
    rms = float(np.sqrt(np.mean(y * y)))
    if rms > 1e-6:
        gain = min(0.055 / rms, 0.52 / max(float(np.max(np.abs(y))), 1e-6))
        y = y * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.52:
        y = y * (0.52 / peak)
    return _fade_edges(y, sr, ms=10.0)


def normalize_dialogue_audio(wav: np.ndarray, sr: int) -> np.ndarray:
    """Keep spoken dialogue warm, clear, and present relative to *narration*."""
    if len(wav) == 0:
        return wav.astype(np.float32)
    y = wav.astype(np.float32) - float(np.mean(wav))
    rms = float(np.sqrt(np.mean(y * y)))
    if rms > 1e-6:
        gain = min(0.095 / rms, 0.90 / max(float(np.max(np.abs(y))), 1e-6))
        y = y * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.90:
        y = y * (0.90 / peak)
    return _fade_edges(y, sr, ms=10.0)


def _to_numpy_wav(wav_tensor) -> np.ndarray:
    if isinstance(wav_tensor, torch.Tensor):
        return wav_tensor.detach().float().cpu().squeeze().numpy().astype(np.float32)
    return np.asarray(wav_tensor, dtype=np.float32).squeeze()


def _generate_with_cached_conds(
    model,
    text: str,
    lang: str,
    ref_path: Optional[str],
    exag: float,
    cfg: float,
):
    global _use_bf16

    gen_kwargs = {
        'text': text,
        'language_id': lang,
        'exaggeration': exag,
        'cfg_weight': cfg,
        'temperature': 0.78,
        'repetition_penalty': 1.25,
    }

    use_cache = bool(ref_path and hasattr(model, 'prepare_conditionals') and hasattr(model, 'conds'))
    if use_cache:
        try:
            if ref_path not in _conds_cache:
                model.prepare_conditionals(ref_path, exaggeration=exag)
                _conds_cache[ref_path] = model.conds
            cached = _conds_cache[ref_path]
            if hasattr(cached, 't3') and hasattr(cached.t3, 'emotion_adv') and cached.t3.emotion_adv is not None:
                cached.t3.emotion_adv = torch.ones_like(cached.t3.emotion_adv) * float(exag)
            model.conds = cached
            gen_kwargs['audio_prompt_path'] = None
        except Exception:
            _conds_cache.pop(ref_path, None)
            gen_kwargs['audio_prompt_path'] = ref_path
    else:
        gen_kwargs['audio_prompt_path'] = ref_path

    def _run():
        if _use_bf16 and torch.cuda.is_available():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                return model.generate(**gen_kwargs)
        return model.generate(**gen_kwargs)

    try:
        return _run()
    except Exception:
        if _use_bf16:
            _use_bf16 = False
            try:
                return model.generate(**gen_kwargs)
            except Exception:
                pass
        if gen_kwargs.get('audio_prompt_path') is None and ref_path:
            _conds_cache.pop(ref_path, None)
            gen_kwargs['audio_prompt_path'] = ref_path
            return model.generate(**gen_kwargs)
        raise


class SpeechRequest(BaseModel):
    input: str
    voice: str = 'shiro'
    instructions: Optional[str] = None
    language: Optional[str] = None
    speed: Optional[float] = 1.0
    response_format: Optional[str] = 'wav'


@app.on_event('startup')
def warmup():
    model = get_model()
    warmup_ref = VOICE_PROFILES['shiro']['ref']
    if os.path.exists(warmup_ref):
        try:
            with _lock, torch.inference_mode():
                _generate_with_cached_conds(
                    model=model,
                    text='Hola.',
                    lang='es',
                    ref_path=warmup_ref,
                    exag=0.58,
                    cfg=0.15,
                )
        except Exception as exc:
            print(f'Warmup non-fatal warning: {exc}', flush=True)
    print('Chatterbox-TTS ready', flush=True)


@app.get('/health')
def health():
    return {'ok': True, 'engine': 'chatterbox-multilingual', 'profiles': list(VOICE_PROFILES.keys())}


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
    prev_is_whisper: Optional[bool] = None

    with _lock, torch.inference_mode():
        model = get_model()
        out_sr = int(getattr(model, 'sr', 24000))
        for is_whisper, seg_text in segments:
            seg_profile_key = whisper_key if (is_whisper and whisper_key) else voice_key
            seg_profile = VOICE_PROFILES[seg_profile_key]
            lang = resolve_language(req.language, seg_profile['lang'])

            cleaned_seg, tags, exag, cfg = extract_emotion_params(
                seg_text,
                seg_profile['exaggeration'],
                seg_profile['cfg_weight'],
                lang=lang,
            )
            if not cleaned_seg:
                continue

            is_intimate = is_whisper or ('whisper' in seg_profile_key)
            if not is_whisper and whisper_key and any(t in WHISPER_TRIGGER_TAGS for t in tags):
                seg_profile = VOICE_PROFILES[whisper_key]
                exag = seg_profile['exaggeration']
                cfg = seg_profile['cfg_weight']
                is_intimate = True

            ref_path = select_reference_path(seg_profile, tags, is_intimate)
            wav_tensor = _generate_with_cached_conds(
                model=model,
                text=cleaned_seg,
                lang=lang,
                ref_path=ref_path,
                exag=exag,
                cfg=cfg,
            )
            np_wav = _to_numpy_wav(wav_tensor)
            if is_intimate:
                np_wav = apply_intimate_narration_fx(np_wav, out_sr)
            else:
                np_wav = normalize_dialogue_audio(np_wav, out_sr)

            if chunks:
                pause_sec = 0.32 if (prev_is_whisper is not None and prev_is_whisper != is_whisper) else 0.18
                chunks.append(np.zeros(int(out_sr * pause_sec), dtype=np.float32))
            chunks.append(np_wav)
            prev_is_whisper = is_whisper

    if not chunks:
        raise HTTPException(status_code=400, detail='Empty input text')

    final_wav = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    buf = io.BytesIO()
    sf.write(buf, final_wav, out_sr, format='WAV')
    return Response(content=buf.getvalue(), media_type='audio/wav')


if __name__ == '__main__':
    port = int(os.environ.get('MODEL_PORT', '8000'))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level='info')
