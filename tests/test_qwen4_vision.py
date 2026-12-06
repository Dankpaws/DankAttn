"""Unit tests for Qwen4 vision preprocessing, chat-encoder alignment, and Anthropic media translation.

Runs standalone with no model weights or tokenizer.json required:
  python3 -m unittest tests/test_qwen4_vision.py -v
"""
from __future__ import annotations

import base64
import io
import os
import sys
import unittest

import numpy as np
from PIL import Image

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "server"))

import anthropic_compat as ac
import engine_frontend as ef
import qwen4_encoding as qe
import vision_preproc as vp


def _img_data_uri(img: Image.Image, fmt: str = "PNG", **save_kw) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kw)
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


class _StubTokenizer:
    """Minimal TokenizerProtocol for Qwen4ChatEncoder unit tests."""

    def __init__(self):
        self.vocab: dict[str, int] = {
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<|vision_start|>": 3,
            "<|vision_end|>": 4,
            "<|image_pad|>": 5,
            "<|video_pad|>": 6,
            "<think>": 7,
            "</think>": 8,
            "<tool_call>": 9,
            "</tool_call>": 10,
        }
        self._next = 100

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            out: list[int] = []
            i = 0
            while i < len(text):
                matched = False
                for tok, tid in self.vocab.items():
                    if text.startswith(tok, i):
                        out.append(tid)
                        i += len(tok)
                        matched = True
                        break
                if not matched:
                    out.append(self._intern(text[i]))
                    i += 1
            return out
        return [self._intern(ch) for ch in text]

    def _intern(self, s: str) -> int:
        if s not in self.vocab:
            self.vocab[s] = self._next
            self._next += 1
        return self.vocab[s]


class TestVisionPreproc(unittest.TestCase):
    def test_exif_transpose_orientation_6(self):
        # 640x320 raw pixels tagged with EXIF Orientation=6 (rotate 90 CW -> 320x640)
        raw_img = Image.new("RGB", (640, 320), (10, 20, 30))
        exif = raw_img.getexif()
        exif[274] = 6  # Orientation = Rotate 90 CW
        uri = _img_data_uri(raw_img, fmt="JPEG", exif=exif, quality=95)
        res = vp.preprocess_image_qwen(uri)
        # Upright image is 320 wide x 640 tall -> wp < hp
        self.assertGreater(res["h"], res["w"])
        self.assertEqual((res["h"], res["w"]), (640 // 16, 320 // 16))

    def test_rgba_transparent_composites_onto_white(self):
        # Fully transparent black pixels (0, 0, 0, 0) must composite to white (+1.0), not black (-1.0)
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        res = vp.qwen_patches(img)
        bf16_u16 = np.frombuffer(res["pixels_bf16"], dtype=np.uint16)
        f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
        self.assertTrue(np.allclose(f32, 1.0, atol=1e-2))

    def test_palette_transparency_composites_onto_white(self):
        rgba = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        pal = rgba.convert("P")
        pal.info["transparency"] = 0
        res = vp.qwen_patches(pal)
        bf16_u16 = np.frombuffer(res["pixels_bf16"], dtype=np.uint16)
        f32 = (bf16_u16.astype(np.uint32) << 16).view(np.float32)
        self.assertTrue(np.allclose(f32, 1.0, atol=1e-2))

    def test_detail_low_vs_high(self):
        big = Image.new("RGB", (1600, 1600), (120, 140, 160))
        uri = _img_data_uri(big, fmt="PNG")
        low = vp.preprocess_images_qwen([(uri, "low")])[0]
        high = vp.preprocess_images_qwen([(uri, "high")])[0]
        self.assertLessEqual(low["n_tokens"], vp.QWEN_LOW_MAX_PIXELS // (32 * 32))
        self.assertGreater(high["n_tokens"], low["n_tokens"])

    def test_total_token_budget_and_parallel_order(self):
        red = _img_data_uri(Image.new("RGB", (512, 512), (255, 0, 0)))
        blue = _img_data_uri(Image.new("RGB", (512, 512), (0, 0, 255)))
        imgs = vp.preprocess_images_qwen([(red, "high"), (blue, "high")], max_total_tokens=1024)
        self.assertEqual(len(imgs), 2)
        self.assertNotEqual(imgs[0]["hash_u64"], imgs[1]["hash_u64"])
        # Order preserved: red first, blue second
        self.assertEqual(imgs[0]["hash_u64"], vp.preprocess_image_qwen(red)["hash_u64"])
        self.assertEqual(imgs[1]["hash_u64"], vp.preprocess_image_qwen(blue)["hash_u64"])
        with self.assertRaisesRegex(ValueError, "total image tokens"):
            vp.preprocess_images_qwen([(red, "high"), (blue, "high")], max_total_tokens=100)


class TestEncoderAndAnthropicAlignment(unittest.TestCase):
    def test_tool_result_reordering_keeps_images_aligned(self):
        tok = _StubTokenizer()
        enc = qe.Qwen4ChatEncoder(tok)
        body = {
            "messages": [
                {"role": "user", "content": "Fetch two screenshots."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "snap", "arguments": '{"n": 1}'}},
                        {"id": "call_2", "type": "function", "function": {"name": "snap", "arguments": '{"n": 2}'}},
                    ],
                },
                # Intentionally out of order: call_2 arrives before call_1
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,TWO", "detail": "low"}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,ONE", "detail": "high"}}],
                },
            ]
        }
        msgs = ef.normalize_messages(body, keep_vision=True)
        norm_msgs = enc.normalize_messages(msgs)
        segs = enc.encode(norm_msgs, add_generation_prompt=True)
        ids = enc.to_tokens(segs)
        specs = vp.extract_image_specs(norm_msgs)
        self.assertEqual(ids.count(tok.vocab["<|image_pad|>"]), 2)
        self.assertEqual(specs, [("data:image/png;base64,ONE", "high"), ("data:image/png;base64,TWO", "low")])

    def test_extract_image_specs_ignores_non_image_type(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello", "image_url": "should_be_ignored"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            }
        ]
        self.assertEqual(vp.extract_image_specs(msgs), [("data:image/png;base64,AAA", "auto")])

    def test_video_emits_video_pad(self):
        tok = _StubTokenizer()
        enc = qe.Qwen4ChatEncoder(tok)
        body = {"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "https://x/v.mp4"}}]}]}
        msgs = ef.normalize_messages(body, keep_vision=True)
        ids = enc.to_tokens(enc.encode(msgs, add_generation_prompt=True))
        self.assertIn(tok.vocab["<|video_pad|>"], ids)

    def test_anthropic_image_blocks_in_user_and_tool_result(self):
        anth = {
            "model": "qwen4-35b",
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look:"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUFB"}},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.jpg"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "Screenshot:"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QkJC"}},
                            ],
                        }
                    ],
                },
            ],
        }
        oai = ac.anthropic_to_openai(anth, "qwen4-35b")
        self.assertEqual(len(oai["messages"]), 2)
        user_parts = oai["messages"][0]["content"]
        self.assertEqual(user_parts[0], {"type": "text", "text": "Look:"})
        self.assertEqual(user_parts[1], {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}})
        self.assertEqual(user_parts[2], {"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}})
        tool_parts = oai["messages"][1]["content"]
        self.assertEqual(oai["messages"][1]["role"], "tool")
        self.assertEqual(tool_parts[0], {"type": "text", "text": "Screenshot:"})
        self.assertEqual(tool_parts[1], {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QkJC"}})

    def test_anthropic_text_only_unchanged(self):
        anth = {
            "model": "qwen4-35b",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        }
        oai = ac.anthropic_to_openai(anth, "qwen4-35b")
        self.assertEqual(oai["messages"][0]["content"], "hi")


if __name__ == "__main__":
    unittest.main()
