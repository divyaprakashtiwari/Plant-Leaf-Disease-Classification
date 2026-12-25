# Plant Leaf Disease Classification

A model that looks at a photo of a pepper, potato or tomato leaf and says which of 15 conditions it sees, healthy included. A small Streamlit app lets you upload a photo and get an answer with a confidence score.

This is my Week 2 (Deep Learning) project, DL-02, for the Bleep Education internship.

Domain: agriculture
Dataset: PlantVillage, Kaggle copy by emmarex
Task: 15-class image classification

## What I was trying to do

Identify healthy and diseased leaves from images, for the crops and diseases that are in the dataset. My goals were:

- build a baseline CNN and see how far a small network gets on its own
- compare it with transfer learning from a pretrained model
- evaluate on photos the model never saw, and look closely at the mistakes
- wrap the final model in an app that also says when it is not sure

## Dataset

PlantVillage from Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease

It has 20,638 photos in 15 classes (pepper, potato and tomato leaves). The photos are 256x256 and taken on plain backgrounds. The classes are uneven. Tomato yellow leaf curl virus has 3,208 photos, while potato healthy has only 152.

The images are not in this repo. Download the zip from Kaggle if you want to retrain (see "Retraining" below).

## How it works

1. Split the photos 70/15/15 into train, validation and test (stratified, seed 42): 14,446 / 3,096 / 3,096 photos. The script checks that no photo is in two splits. The split is saved in `results/split_files.csv`.
2. Resize to 224x224. Training photos get random flips, small rotations, zoom and contrast changes. Validation and test photos are left alone.
3. Class weights (from 0.43 to 9.09) are used during training because of the uneven classes.
4. Baseline: a small CNN trained from scratch (four conv blocks, 243,823 parameters).
5. Main model: EfficientNetB0 with ImageNet weights. First only the new final layer was trained (19,215 trainable parameters, 8 epochs). Then the top 30 layers were unfrozen and trained for 10 epochs at a learning rate of 1e-5, with the batch norm layers kept frozen.
6. The confidence cutoff for the "not sure" warning was chosen on the validation set. The test set was used once, at the end.

All of this is in `notebooks/02_plant_disease.ipynb`. I trained on a free Colab T4 GPU with TensorFlow 2.22.0.

## Results

Validation set (used to pick the model):

| Model | Parameters | Accuracy | Macro F1 |
|---|---|---|---|
| Baseline CNN | 243,823 | 0.681 | 0.655 |
| EfficientNetB0, fine-tuned | 4,068,786 | 0.943 | 0.940 |

Test set (3,096 photos, used once): accuracy 0.945, macro F1 0.944, macro precision 0.943, macro recall 0.948. 170 photos were wrong.

The baseline learning curve is jumpy on validation data even though the training curve is smooth, and I did not tune it further. The fine-tuned model's training and validation curves stay close together.

Weakest classes on the test set:

| Class | What happens | Number |
|---|---|---|
| Tomato early blight | often missed | recall 0.793 |
| Tomato target spot | often predicted wrongly for other classes | precision 0.740 |
| Potato healthy | only 23 test photos, so a few errors move the score | precision 0.852 |

Most confusions are tomato diseases with similar brown spots. Wrongly called target spot: spider mites (18), early blight (14), septoria leaf spot (11), bacterial spot (10), leaf mold (8). Some wrong answers come with high confidence, so a high score does not mean a correct answer.

The app flags an answer as low confidence when the top score is below 0.7. On the test set the model answered 92.4% of photos. Those answers were right 97.5% of the time, and the flagged 7.6% were right 58.9% of the time. The cutoff was chosen on validation photos of the 15 known classes. I have not tested it on plants outside the dataset.

Full per-class numbers are in `results/test_classification_report.csv`.

## Screenshots

![Learning curves](results/transfer_curves.png)
![Confusion matrix](results/confusion_matrix.png)
![Misclassified photos](results/misclassified_examples.png)
![App, check a leaf](results/screenshots/check-leaf.png)
![App, how well it works](results/screenshots/how-well-it-works.png)

## Project layout

```
app.py                   Streamlit app
src/predict.py           loads the model and predicts
src/info.py              short plain-language notes for each class
tests/                   pytest tests
notebooks/               training notebook (Colab)
results/                 model, curves, metrics, class names
sample_images/           15 test photos, one per class, for trying the app
reports/                 PDF project report
.streamlit/config.toml   app theme
```

## Setup

I used Python 3.13 on Windows. TensorFlow wheels depend on the Python version, so another version may need a different TensorFlow release.

```
git clone https://github.com/divyaprakashtiwari/plant-disease-classification.git
cd plant-disease-classification
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux, activate with `source venv/bin/activate`. No API keys or other configuration are needed.

## Run

```
streamlit run app.py
```

It opens at http://localhost:8501. Upload a leaf photo or pick one of the samples. The first check is slower because the model loads then.

Run the tests with:

```
python -m pytest -v
```

## Retraining

1. Put the Kaggle zip at `MyDrive/plant-disease/archive.zip` in Google Drive.
2. Open the notebook in Colab, switch to a GPU runtime and run all cells.
3. Copy the files it saves (model, class names, model info, charts) into `results/`.

## Limitations

- The photos are lab-style, one leaf on a plain background. I have not tried field photos and expect lower accuracy on them.
- The dataset has several photos of the same leaf, and the split was random per photo, so some test photos probably look very similar to training photos. The test score is likely a bit optimistic.
- Only 15 classes are covered. Anything else will still get an answer, and the confidence warning is not a reliable way to catch it.
- I ran each experiment once. There are no repeated runs or confidence intervals, so the small gap between validation (0.943) and test (0.945) should not be over-read.
- The validation loss was still falling at the end of fine-tuning, so longer training might help a little.
- The text in the app describing each disease is general and short. It is not treatment advice.

## Ideas for later

- Test on photos taken in the field
- Group the split by leaf if leaf IDs can be recovered
- Show heatmaps (Grad-CAM) of where the model looks
- Add an "other / not a leaf" class
- Try a larger EfficientNet and compare

## Pretrained model and credits

The main model starts from EfficientNetB0 weights trained on ImageNet, loaded through Keras. Everything after that was trained on PlantVillage by me. Thanks to the PlantVillage authors and the Kaggle uploader for the data, and to Bleep Education for the project brief.

## References

- Hughes, D. P. and Salathe, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060.
- Tan, M. and Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. ICML 2019.
- Deng, J. et al. (2009). ImageNet: A large-scale hierarchical image database. CVPR 2009.
- TensorFlow and Keras, scikit-learn, Streamlit documentation.