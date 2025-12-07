# AI Image Classification Assistant

**Student:** Oscar Cortez  
**Course:** ITAI 2277 – Artificial Intelligence Resource  
**Instructor:** Sitaram Ayyagari  
**Semester:** Fall 2025  

## Overview

This project is a simple AI assistant that:

- Accepts text commands from the user
- Classifies images using a pretrained ResNet18 model (ImageNet)
- Logs results (image path, predicted label, confidence) to a JSONL file

It demonstrates integration of:

- Natural language processing (rule-based command parser)
- Computer vision (CNN image classifier)
- Basic process automation (logging and reproducibility)

## Installation

1. Make sure Python 3.10+ is installed.
2. Install dependencies:

```bash
pip install -r requirements.txt
