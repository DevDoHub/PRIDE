#!/bin/bash
# Download CLIP ViT-B/16 pretrained weights
# Size: ~335MB

CACHE_DIR="${HOME}/.cache/clip"
FILENAME="ViT-B-16.pt"
FILEPATH="${CACHE_DIR}/${FILENAME}"
URL="https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb2988127a1b/ViT-B-16.pt"

if [ -f "$FILEPATH" ]; then
    echo "CLIP ViT-B/16 weights already exist at $FILEPATH"
    echo "Size: $(du -h "$FILEPATH" | cut -f1)"
    exit 0
fi

mkdir -p "$CACHE_DIR"
echo "Downloading CLIP ViT-B/16 to $FILEPATH ..."
wget -O "$FILEPATH" "$URL"

if [ $? -eq 0 ]; then
    echo "Done. Size: $(du -h "$FILEPATH" | cut -f1)"
else
    echo "Download failed!"
    rm -f "$FILEPATH"
    exit 1
fi
