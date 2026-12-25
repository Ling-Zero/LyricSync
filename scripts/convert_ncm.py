"""将网易云音乐 .ncm 文件批量转换为标准 .mp3 / .flac 音频格式。"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import struct
from pathlib import Path

from Crypto.Cipher import AES

CORE_KEY = binascii.a2b_hex("687A4852416D736F356B496E62617857")
META_KEY = binascii.a2b_hex("2331346C6A6B5F215C5D2630553C2728")


def _unpad(data: bytes) -> bytes:
    pad = data[-1]
    return data[:-pad]


def convert_ncm_file(ncm_path: Path, out_dir: Path | None = None) -> Path:
    """解码单个 .ncm 文件并输出为原始 .mp3 或 .flac 文件。"""
    with ncm_path.open("rb") as f:
        header = f.read(8)
        if header != b"CTENFDAM":
            raise ValueError(f"不是有效的 NCM 文件: {ncm_path}")
        f.seek(2, 1)

        # 1. 读取并解密 RC4 密钥
        key_len = struct.unpack("<I", f.read(4))[0]
        key_data = bytearray(f.read(key_len))
        for i in range(len(key_data)):
            key_data[i] ^= 0x64
        cryptor = AES.new(CORE_KEY, AES.MODE_ECB)
        key_data = _unpad(cryptor.decrypt(bytes(key_data)))[17:]

        # 2. 生成 RC4 S-Box
        key_box = bytearray(range(256))
        c = 0
        last_byte = 0
        key_offset = 0
        key_length = len(key_data)
        for i in range(256):
            swap = key_box[i]
            c = (swap + last_byte + key_data[key_offset]) & 0xFF
            key_offset += 1
            if key_offset >= key_length:
                key_offset = 0
            key_box[i] = key_box[c]
            key_box[c] = swap
            last_byte = c

        # 3. 读取元数据（获取格式 mp3 / flac）
        meta_len = struct.unpack("<I", f.read(4))[0]
        audio_format = "mp3"
        if meta_len > 0:
            meta_data = bytearray(f.read(meta_len))
            for i in range(len(meta_data)):
                meta_data[i] ^= 0x63
            meta_b64 = base64.b64decode(bytes(meta_data)[22:])
            meta_cryptor = AES.new(META_KEY, AES.MODE_ECB)
            meta_json_bytes = _unpad(meta_cryptor.decrypt(meta_b64))[6:]
            meta_info = json.loads(meta_json_bytes.decode("utf-8"))
            audio_format = meta_info.get("format", "mp3")

        # 4. 跳过 CRC 与专辑封面
        f.seek(5, 1)
        image_space = struct.unpack("<I", f.read(4))[0]
        image_size = struct.unpack("<I", f.read(4))[0]
        if image_space > 0:
            f.seek(image_space, 1)
        elif image_size > 0:
            f.seek(image_size, 1)

        # 5. RC4 流式解密音频体
        target_dir = out_dir or ncm_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{ncm_path.stem}.{audio_format}"

        with out_path.open("wb") as out_f:
            while True:
                chunk = bytearray(f.read(0x8000))
                if not chunk:
                    break
                for i in range(1, len(chunk) + 1):
                    j = i & 0xFF
                    chunk[i - 1] ^= key_box[
                        (key_box[j] + key_box[(key_box[j] + j) & 0xFF]) & 0xFF
                    ]
                out_f.write(chunk)

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="批量转换 .ncm 文件为 .mp3/.flac")
    parser.add_argument("input_dir", type=Path, help="包含 .ncm 文件的目录")
    parser.add_argument("--out-dir", type=Path, default=None, help="输出目录（默认原地输出）")
    parser.add_argument("--remove-ncm", action="store_true", help="转换成功后删除原 .ncm 文件")
    args = parser.parse_args()

    ncm_files = sorted(args.input_dir.rglob("*.ncm"))
    if not ncm_files:
        print(f"未找到 .ncm 文件: {args.input_dir}")
        return

    print(f"发现 {len(ncm_files)} 个 .ncm 文件，开始转换...")
    for ncm_path in ncm_files:
        out_path = convert_ncm_file(ncm_path, args.out_dir)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"[OK] {ncm_path.name} -> {out_path.name} ({size_mb:.2f} MB)")
        if args.remove_ncm:
            ncm_path.unlink()


if __name__ == "__main__":
    main()
