#!/usr/bin/env python
# coding: utf-8

# # Introduction to Deep Learning, Assignment 2, Task 2
# 
# In this notebook I train encoder-decoder LSTMs to add and subtract two numbers, with text and images as input and output.

# In[ ]:


import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

torch.manual_seed(42)
np.random.seed(42)

# In Colab the results are saved on Google Drive, so they survive a lost runtime
try:
    from google.colab import drive
    drive.mount('/content/drive')
    RESULTS = '/content/drive/MyDrive/IDL_A2/results_task2'
except ImportError:
    RESULTS = './results_task2'
os.makedirs(RESULTS, exist_ok=True)


def save_fig(name):
    safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name)
    plt.savefig(f'{RESULTS}/{safe}.png', dpi=120, bbox_inches='tight')


# # Function definitions for creating the datasets
# 
# First we need to create our datasets that are going to be used for training our models.

# In[ ]:


# Create plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)      # Randomized y coordinates

    for i in range(number_of_images): # Generate line coordinates
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '*':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '/':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)

    return blank_images


# In[ ]:


def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72 ' -> answer of the arithmetic text query
    y_img : Stack of MNIST images corresponding to the answer (3 x 28 x 28) -> sequence of 3 images of size 28x28
    """
    num_indices = [np.where(MNIST_labels == i)[0] for i in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text = []
    X_img = []
    y_text = []
    y_img = []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.


# # Creating our data
# 
# The dataset consists of 20000 samples (additions and subtractions between all 2-digit integers), both as text and as sequences of MNIST images.

# In[ ]:


# Illustrate the generated query/answer pairs

unique_characters = '0123456789+- '       # All unique characters used in the queries (13 in total: digits 0-9, operands +, -, and space ' ')
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (e.g. '22+10')
max_answer_length = 3                     # Maximum length of the answer string (e.g. '-98')

# Load MNIST dataset via torchvision
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
MNIST_data = mnist_train.data.numpy()
MNIST_labels = mnist_train.targets.numpy()

# Create the data
X_text, X_img, y_text, y_img = create_data(highest_integer)
print("Data shapes:")
print(f"X_text: {X_text.shape}, X_img: {X_img.shape}, y_text: {y_text.shape}, y_img: {y_img.shape}")

## Display sample query/answer pairs
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1, 2, i + 1)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(3):
    display_sample(np.random.randint(0, len(X_text)))


# ## Helper functions
# 
# The functions below will help with input/output of the data (one-hot encoding and decoding).

# In[ ]:


# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs

def encode_labels(labels, max_len=3):
    n = len(labels)
    length = len(labels[0])
    char_map = dict(zip(unique_characters, range(len(unique_characters))))
    one_hot = np.zeros([n, length, len(unique_characters)], dtype=np.float32)
    for i, label in enumerate(labels):
        for j, char in enumerate(label):
            one_hot[i, j, char_map[char]] = 1.0
    return torch.tensor(one_hot, dtype=torch.float32)

def decode_labels(logits_or_onehot):
    if isinstance(logits_or_onehot, torch.Tensor):
        pred = torch.argmax(logits_or_onehot, dim=2).cpu().numpy()
    else:
        pred = np.argmax(logits_or_onehot, axis=2)
    predicted = [''.join([unique_characters[i] for i in seq]) for seq in pred]
    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

# Images as float32 tensors for the image models
X_img_tensor = torch.tensor(X_img, dtype=torch.float32)   # (N, 5, 28, 28)
y_img_tensor = torch.tensor(y_img, dtype=torch.float32)   # (N, 3, 28, 28)

print(f"X_text_onehot shape: {X_text_onehot.shape}, y_text_onehot shape: {y_text_onehot.shape}")


# ---
# ---
# 
# ## I. Text-to-Text RNN Model
# 
# Starter model, the only change is `num_layers` for the encoder. With 2 layers the context vector is the hidden state of the last layer.

# In[ ]:


class Text2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length, num_layers=1):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len

        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)

        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (num_layers, Batch, hidden_size)

        # Last layer's hidden state as (Batch, 1, hidden_size), repeated 3 times
        context = h_n[-1:].permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)

        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits


# ### Training and evaluation
# 
# The starter training loop in a function, with character accuracy (share of correct characters) and sequence accuracy (all 3 characters correct) on the test set, and at the end also on the train set.

# In[ ]:


def evaluate(model, loader):
    # Character accuracy (share of correct characters) and sequence accuracy (all 3 characters correct)
    model.eval()
    correct_chars = 0
    correct_sequences = 0
    total_sequences = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=2) # (Batch, 3)
            correct_chars += (preds == batch_y).sum().item()
            correct_sequences += (preds == batch_y).all(dim=1).sum().item()
            total_sequences += len(batch_x)
    return correct_chars / (total_sequences * max_answer_length), correct_sequences / total_sequences


def train_text_model(model, X_train, X_test, y_train, y_test, epochs=10):
    # Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
    y_train_indices = torch.argmax(y_train, dim=2)
    y_test_indices = torch.argmax(y_test, dim=2)

    train_loader = DataLoader(TensorDataset(X_train, y_train_indices), batch_size=128, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test_indices), batch_size=128, shuffle=False)

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x) # (Batch, 3, 13)
            # Flatten batch and sequence dimensions for cross entropy
            loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        char_acc, seq_acc = evaluate(model, test_loader)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(X_train):.4f} - Test Char Accuracy: {char_acc*100:.2f}% - Test Seq Accuracy: {seq_acc*100:.2f}%")

    train_char, train_seq = evaluate(model, train_loader)
    return dict(train_char=train_char, train_seq=train_seq, test_char=char_acc, test_seq=seq_acc)


# ### Failure analysis
# 
# Character error per output position, sequence error for + and -, and examples of wrong predictions.

# In[ ]:


def failure_analysis(model, X_test, y_test, name):
    model.eval()
    with torch.no_grad():
        preds = decode_labels(model(X_test.to(device)))
    df = pd.DataFrame({'query': decode_labels(X_test), 'true': decode_labels(y_test), 'pred': preds})
    df['correct'] = df['pred'] == df['true']
    df['operator'] = np.where(df['query'].str.contains('+', regex=False), '+', '-')

    position_error = [(df['true'].str[i] != df['pred'].str[i]).mean() for i in range(max_answer_length)]
    operator_error = 1 - df.groupby('operator')['correct'].mean()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].bar(['1st', '2nd', '3rd'], position_error)
    axes[0].set_title('Character error per output position')
    axes[1].bar(operator_error.index, operator_error.values)
    axes[1].set_title('Sequence error per operator')
    fig.suptitle(name)
    plt.tight_layout()
    save_fig(f'{name} failures')
    plt.show()

    print('Examples of wrong predictions:')
    print(df[~df['correct']].head(10).to_string())


# ### Generalization vs. memorization and number of encoder layers
# 
# Train/test splits of 50/50, 25/75 and 10/90, each with 1 and 2 encoder layers. 50, 100 and 250 epochs, so every split gets about 4000 updates.

# In[ ]:


text_results = {}
for test_size in [0.5, 0.75, 0.9]:
    X_train, X_test, y_train, y_test = train_test_split(
        X_text_onehot, y_text_onehot, test_size=test_size, random_state=42
    )
    epochs = int(25 / (1 - test_size))   # 50, 100 or 250 epochs, same number of updates
    for num_layers in [1, 2]:
        name = f'Text2Text train {1-test_size:.0%} {num_layers} layer'
        print(f'--- {name}')
        model = Text2TextRNN(num_layers=num_layers)
        text_results[name] = train_text_model(model, X_train, X_test, y_train, y_test, epochs=epochs)
        failure_analysis(model, X_test, y_test, name)
        pd.DataFrame(text_results).T.to_csv(f'{RESULTS}/text2text_results.csv')

pd.DataFrame(text_results).T


# ---
# ---
# 
# ## II. Image-to-Text RNN Model
# 
# Each image goes through a small CNN (2 conv layers with stride 2 and a linear layer), followed by the same LSTM encoder-decoder as text-to-text. Trained on the 50/50 split for 30 epochs.

# In[ ]:


class Img2TextRNN(nn.Module):
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.max_target_len = max_target_len

        # CNN feature extractor, applied to each 28x28 image of the sequence
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # (32, 14, 14)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),  # (64, 7, 7)
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, hidden_size), nn.ReLU()
        )
        self.encoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, 5, 28, 28)
        batch_size, seq_len = x.shape[:2]
        features = self.cnn(x.reshape(batch_size * seq_len, 1, 28, 28))
        features = features.view(batch_size, seq_len, -1)   # (Batch, 5, hidden_size)

        _, (h_n, _) = self.encoder(features)
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1)
        decoder_out, _ = self.decoder(decoder_input)
        return self.fc(decoder_out)                          # (Batch, 3, vocab_size)


# Same 50/50 split as text-to-text (same random_state, so the same queries end up in the test set)
X_train, X_test, y_train, y_test = train_test_split(
    X_img_tensor, y_text_onehot, test_size=0.5, random_state=42
)
img2text = Img2TextRNN()
img_results = {'Img2Text train 50%': train_text_model(img2text, X_train, X_test, y_train, y_test, epochs=30)}
pd.DataFrame(img_results).T.to_csv(f'{RESULTS}/img2text_results.csv')
pd.DataFrame(img_results).T


# ---
# ---
# 
# ## III. Text-to-Image RNN Model
# 
# Text LSTM encoder and LSTM decoder, followed by a linear layer and two `nn.ConvTranspose2d` layers (7x7 to 14x14 to 28x28). BCE loss per pixel, 50/50 split, 30 epochs.

# In[ ]:


class Text2ImgRNN(nn.Module):
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.max_target_len = max_target_len
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Image decoder: hidden state -> (64, 7, 7) -> (32, 14, 14) -> (1, 28, 28)
        self.fc = nn.Linear(hidden_size, 64 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1), nn.Sigmoid()
        )

    def forward(self, x):
        # x: (Batch, 5, vocab_size)
        _, (h_n, _) = self.encoder(x)
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1)
        decoder_out, _ = self.decoder(decoder_input)          # (Batch, 3, hidden_size)

        batch_size = x.size(0)
        h = F.relu(self.fc(decoder_out.reshape(batch_size * self.max_target_len, -1)))
        images = self.deconv(h.view(-1, 64, 7, 7))           # (Batch*3, 1, 28, 28)
        return images.view(batch_size, self.max_target_len, 28, 28)


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(
    X_text_onehot, y_img_tensor, test_size=0.5, random_state=42
)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=128, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=128, shuffle=False)

text2img = Text2ImgRNN().to(device)
optimizer = optim.Adam(text2img.parameters(), lr=1e-3)

epochs = 30
for epoch in range(epochs):
    text2img.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        loss = F.binary_cross_entropy(text2img(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)

    text2img.eval()
    test_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            test_loss += F.binary_cross_entropy(text2img(batch_x), batch_y).item() * len(batch_x)
    print(f"Epoch {epoch+1}/{epochs} - Train BCE: {total_loss/len(X_train):.4f} - Test BCE: {test_loss/len(X_test):.4f}")

# Generated answers for test queries the model has never seen
queries = decode_labels(X_test[:6])
with torch.no_grad():
    generated = text2img(X_test[:6].to(device)).cpu().numpy()

fig, axes = plt.subplots(6, 2, figsize=(5, 7))
for i in range(6):
    axes[i, 0].imshow(np.hstack(y_test[i].numpy()), cmap='gray', vmin=0, vmax=1)
    axes[i, 1].imshow(np.hstack(generated[i]), cmap='gray', vmin=0, vmax=1)
    axes[i, 0].set_ylabel(queries[i], rotation=0, ha='right', va='center')
    for ax in axes[i]:
        ax.set_xticks([])
        ax.set_yticks([])
axes[0, 0].set_title('real answer')
axes[0, 1].set_title('generated')
plt.tight_layout()
save_fig('Text2Img samples')
plt.show()

