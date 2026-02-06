#!/bin/bash
# Push to GitHub
# Run this when network is available

cd "$(dirname "$0\")"

echo "Pushing to GitHub..."
git remote set-url origin https://github.com/sitisadiah-blip/media-pose-bone-extract-too.git
git push -u origin main

echo "Done! Check https://github.com/sitisadiah-blip/media-pose-bone-extract-too"

