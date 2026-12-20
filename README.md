# Invisible text watermarking with a CNN decoder

M.Tech. project by **Sakthi Prabhu Gunasekar** · M. S. Ramaiah University of Applied Sciences, Bengaluru

This image steganography project hides text in photographs by embedding *Dancing Men* symbols in selected pixels. OpenCV separates the recovered symbols, and a convolutional neural network (CNN) built with TensorFlow and Keras reads them back as text.

Across **83 image–message pairs**, the watermarked photographs averaged **0.9881 SSIM**. The recovered text had a **1.71% character error rate**, yet only **21 of 83** messages matched after removing whitespace.

**Try it locally.** Run `python3 summarize.py` from the repository root to [reproduce the results](#reproduce-the-results) using only the Python standard library.

## The same message in two photographs

The third line of the [original message](Input/Secret%20text/skills.txt) reads `Deep Learning`. In the second extraction, a dark mark joins two figures near the middle of that line.

| Rainy London | Greenland ice cap |
| --- | --- |
| ![Four rows of extracted symbols from Rainy London](Output/After%20Watermark%20%20extraction%20-%20Secret_Images/RainyLondon_skills.png) | ![Extracted symbols with a dark mark joining figures on the third line](Output/After%20Watermark%20%20extraction%20-%20Secret_Images/GreelanIceCap_skills.png) |
| [`Deep Learning`](Output/Text_Deciphered/RainyLondon_skills.txt) | [`Deep Lear - ng`](Output/Text_Deciphered/GreelanIceCap_skills.txt) |
| SSIM **0.9966** · **0** character edits | SSIM **0.9947** · **2** character edits |

The two photos retained similar image quality, but the decoder read the third line differently. The example shows why measuring image quality alone misses errors in the recovered text.

[Rainy London photograph](Input/Host_images/RainyLondon.jpg) · [Watermarked photograph](Output/After%20Watermark%20embedded/RainyLondon_skills.png) · [Original symbols](Input/Secret_Images/skills.jpg)

## How it works

1. **Render the message.** Each letter becomes a Dancing Men figure. The dark strokes form a mask that determines which host pixels change.
2. **Embed the watermark.** The original implementation splits the image into 12 tiles. At foreground pixels it clears the four least significant bits of each RGB channel. Background pixels keep their original values.
3. **Extract the symbols.** The decoder looks for that bit pattern to reconstruct a black-and-white image. A host pixel can already have the same pattern, so extra marks can appear. Restoring the host also involves estimating the overwritten bits.
4. **Read the text.** OpenCV groups strokes into lines and isolates characters. The CNN classifies each 80 × 80 grayscale crop. The decoder uses position and spacing to reconstruct words and lines.

The [training script](Code/train.py) uses three convolution and max-pooling blocks, a dense layer with 128 units and 53 output classes covering uppercase letters, lowercase letters and an underscore. The [recognition code](Code/decifer.py) shows how the predicted labels become text.

## Results

The [four recorded runs](Metrics/) contain the same 83 pairs drawn from 9 host images and 11 messages. All measurements except timing agree across runs. Each pair contributes once to the results below.

| Measurement | Result |
| --- | ---: |
| [Watermarked image](Metrics/First_Execution/METRICS_ENCODED_IMAGES_FINAL_12.csv) vs. original, mean SSIM / PSNR | 0.9881 / 44.30 dB |
| [Restored image](Metrics/First_Execution/METRICS_DECODED_IMAGES_FINAL_12.csv) vs. original, mean SSIM / PSNR | 0.9919 / 46.08 dB |
| [Recovered text](Metrics/First_Execution/String_Comparison_final.csv), mean cosine similarity | 0.8953 |
| Mean Levenshtein distance per message | 5.98 edits |
| Character error rate across all messages | 496 / 29,059 = **1.71%** |
| Messages with zero edits after removing whitespace | 21 / 83 = **25.3%** |

**All 21 zero-edit results came from short messages.** There were 34 trials with 49–73 non-whitespace characters. All 49 longer trials (282–715 characters) had at least one edit. The two groups used different texts, so length alone may not explain the difference.

SSIM measures structural similarity. PSNR measures the strength of the image signal relative to distortion. The character error rate counts insertions, deletions and substitutions relative to the total reference length. A zero edit distance here allows spacing and line breaks to change.

## Reproduce the results

Run from the repository root with Python 3.8 or later. The [summary script](summarize.py) uses only the standard library.

```bash
python3 summarize.py
python3 summarize.py --check-text
```

The first command checks all 12 CSV files and computes the table. The second also compares [original messages](Input/Secret%20text/) with [saved outputs](Output/Text_Deciphered/) and recalculates edit distances after removing whitespace.

The check reproduces the logged counts and distances for **82 of 83 pairs**. The archived [Autumn3_Level.txt](Output/Text_Deciphered/Autumn3_Level.txt) is empty, so its five recorded edits come from the CSV alone. Eight of the 82 nonempty outputs match the original files byte for byte.

## Project scope

The repository includes the [training and recognition scripts](Code/), [sample inputs](Input/), [intermediate images and decoded text](Output/) and measurement files. The original embedding application, training folders (`Sample_DT/train` and `Sample_DT/val`) and trained weights (`alpha.h5`) are absent. A full training and watermarking run requires those components.

The CNN scripts use TensorFlow, OpenCV and NumPy. [Training](Code/train.py) expects the two folders above in the working directory. The [example recognition script](Code/test.py) expects an extracted symbol image named `123.jpg` and the trained model `alpha.h5` in that directory. The [results summary](summarize.py) runs independently of these scripts.

The experiments did not test resizing or JPEG recompression. Either can change the low-order bits used for recovery. The symbols alone do not provide encryption.

[Project report](Documents/CBS_Ver2.0.pdf) by Sakthi Gunasekar and Dr. Subarna Chatterjee · [Implementation notes](Documents/Code_Explanation%20Details.docx)
