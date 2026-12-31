#!/usr/bin/env python3
"""
Preprocess enwiki9 XML for compression:
1. Strip XML tags and markup
2. Keep only text content
3. Normalize whitespace
4. Handle Wikipedia-specific markup

This reduces entropy because XML markup is highly predictable/repetitive.
"""

import re
import sys

def preprocess_enwiki(data: bytes) -> bytes:
    text = data.decode('utf-8', errors='replace')
    
    # Remove XML tags (<tag>, </tag>, <tag attr="val">)
    text = re.sub(r'<[^>]*>', '', text)
    
    # Remove Wikipedia wiki markup
    # Remove links: [[link|text]] -> text, [[link]] -> link
    text = re.sub(r'\[\[([^\]]*\|)([^\]]*)\]\]', r'\2', text)
    text = re.sub(r'\[\[([^\]]+)\]\]', r'\1', text)
    
    # Remove templates: {{template|params}} -> keep params after |
    text = re.sub(r'\{\{[^\}]*\|([^}]*)\}\}', r'\1', text)
    text = re.sub(r'\{\{[^\}]*\}\}', '', text)
    
    # Remove HTML entities: &amp; -> &, &lt; -> <, etc.
    text = text.replace('&amp;', '&')
    text = text.replace('&lt;', '<')
    text = text.replace('&gt;', '>')
    text = text.replace('&quot;', '"')
    text = text.replace('&apos;', "'")
    text = text.replace('&nbsp;', ' ')
    
    # Normalize whitespace: multiple spaces -> single, multiple newlines -> double
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip leading/trailing whitespace on each line
    lines = text.split('\n')
    lines = [line.strip() for line in lines]
    text = '\n'.join(lines)
    
    # Remove empty lines
    text = re.sub(r'\n\s*\n', '\n', text)
    
    return text.encode('utf-8', errors='replace')

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python3 preprocess_enwiki.py <input> <output>")
        sys.exit(1)
    
    with open(sys.argv[1], 'rb') as f:
        data = f.read()
    
    processed = preprocess_enwiki(data)
    
    with open(sys.argv[2], 'wb') as f:
        f.write(processed)
    
    print(f"Original: {len(data)} bytes ({len(data)/1e6:.1f} MB)")
    print(f"Processed: {len(processed)} bytes ({len(processed)/1e6:.1f} MB)")
    print(f"Reduction: {(1 - len(processed)/len(data))*100:.1f}%")