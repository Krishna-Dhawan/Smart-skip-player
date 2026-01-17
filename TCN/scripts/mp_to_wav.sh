#!/bin/bash
cd train_data/source/Batch1;

#different extention each time
for item in *.mkv; do
    ffmpeg -i $item -ac 1 -ar 16000 -acodec pcm_s16le  $item.wav;
done
