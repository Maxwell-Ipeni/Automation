#!/usr/bin/env python3
"""Debug WebSocket MessagePack format"""
import msgpack
import json

# Sample raw bytes from logs
samples = [
    b'\x92\xa41505\x81\xa10\x82\xa5count\x02\xa6amount\x81\xa3KES\xcd:q',
]

for i, data in enumerate(samples):
    print(f"Sample {i}: {len(data)} bytes")
    print(f"  Raw: {data}")
    try:
        decoded = msgpack.unpackb(data, raw=False)
        print(f"  Decoded: {json.dumps(decoded, indent=2)}")
    except Exception as e:
        print(f"  Decode error: {e}")
    print()