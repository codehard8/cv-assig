# Report text (plain sections used by make_report.py)

## DATA
The dataset has three classes: pizza, steak and sushi. It came already split into train (225 images) and test (75 images). As asked, I combined both folders into one set of 300 images (pizza 103, steak 94, sushi 103).

For evaluation I used RepeatedStratifiedKFold from scikit-learn with 5 splits, 5 repeats and random_state = 42. This gives 25 train/test splits. Each split has 240 training and 60 test images, and the class ratio stays the same in every fold. I used exactly the same 25 splits for every method so the results can be compared fairly.

In every fold I calculated accuracy, precision, recall and F1-score on the test part. Precision, recall and F1 are macro averages over the three classes. The tables show the mean and standard deviation over the 25 folds. The confusion matrices are added up over all 25 test folds. Since each image is tested once in every repeat, the total count is 1500.

For the positive and negative images I used the SVM decision score. Every image gets a score for each class from the folds where it was in the test set (averaged over the 5 repeats). For each class I sorted all 300 images by that class score. The 10 images with the highest score are the positives and the 10 with the lowest score are the negatives. A green border means the decision is correct and a red border means it is wrong.

## A1_METHOD
Steps I followed:

1. Convert each image to grayscale and resize it to 256 x 256.

2. Dense SIFT: instead of detecting keypoints, I placed keypoints on a regular grid with a step of 8 pixels, at three patch sizes (8, 16 and 24 pixels). OpenCV SIFT then computes a 128-dimensional descriptor at each point. This gives 2883 descriptors per image.

3. Visual words: I built the vocabulary with MiniBatch k-means for K = 10, 50, 100, 200 and 400. I built the vocabulary again inside every fold, using only the training images (300 random descriptors from each training image). This way the test images are never used to build the vocabulary.

4. Bag of words: each descriptor is assigned to its nearest visual word, and each image becomes a histogram with K bins. I normalized the histogram so it sums to 1, took the square root, and then standardized the features.

5. Classifier: LinearSVC from scikit-learn with C = 1 (one-vs-rest for the three classes).

## A1_DISCUSSION
Accuracy generally goes up as the number of visual words increases. It goes from 49% with K = 10 to 62.5% with K = 400, which was the best setting. K = 100 was slightly lower than K = 50, but the difference is smaller than the standard deviation, so I think it is just random variation between folds. With only 10 words the vocabulary is too small to describe the different textures, so many images end up with similar histograms.

Even the best result is not very high. The confusion matrix for K = 400 shows that all three classes get mixed up with each other, and sushi has the lowest recall (57%). In the positive/negative figure, one of the top pizza images is actually a tray of sushi rolls: lots of small round shapes look similar to pizza toppings in terms of SIFT texture. Two steak plates also appear in the top sushi list. SIFT only uses grayscale gradients, so it loses colour, which is very important for food (red tomato, brown meat, white rice). The bag of words model also throws away where the patches are in the image.

## A2_METHOD
For this part I used five pre-trained CNN models from Hugging Face (loaded with the timm library). The name of every model contains "1k" or "21k", meaning it was trained on ImageNet-1K or ImageNet-21K. I did not use the most common models like ResNet-50, VGG-16, EfficientNet or MobileNet. Instead I picked five different and less commonly used architectures: TResNet-M, ResNeSt-50d, DLA-34, ReXNet-150 and GhostNetV2.

I removed the last classification layer of each model (num_classes = 0) and used the output of the global average pooling layer as the image encoding. The models were not fine-tuned. They were only used to extract features. Each image was pre-processed with the model's own settings (resize, center crop and ImageNet normalization). After that I standardized the features and trained a LinearSVC (C = 1), with the same 25 folds as in Assignment 1.

## A2_DISCUSSION
All five pre-trained models did much better than the Dense SIFT method. The best model was TResNet-M trained on ImageNet-21K, with 97.1% accuracy and the smallest standard deviation (1.5%). It was followed by ReXNet-150 (96.1%), ResNeSt-50d (95.2%) and GhostNetV2 (93.2%). DLA-34 was the lowest at 89.4%. This is probably because it is the smallest model and gives only 512 features, compared with 1280 to 2048 for the others.

I think TResNet is the best partly because it was trained on ImageNet-21K, which has many more classes, including many food types, so its features are more detailed. For TResNet, steak is recognized almost perfectly (469 of 470). Most mistakes are pizza images predicted as steak or sushi. All 60 images in its positive/negative figure are correct, and the positives look like typical examples of each class. The weaker models make more mistakes between pizza and sushi, which matches what I saw in Assignment 1.

## CONCLUSION
Using a pre-trained CNN as a feature extractor with a simple linear SVM worked much better than Dense SIFT with bag of words on this dataset. The best Dense SIFT result was 62.5% (K = 400) and the best CNN result was 97.1% (TResNet-M, ImageNet-21K). The CNN features also had lower variation between folds. For Dense SIFT, using more visual words helped. For the CNNs, the model trained on the bigger ImageNet-21K dataset was the best. The code, notebooks and all figures are in my GitHub repository.
