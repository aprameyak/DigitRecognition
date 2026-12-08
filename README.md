# DigitRecognition

A neural network that classifies handwritten digits from MNIST.

## Overview

DigitRecognition builds and trains a feedforward neural network with TensorFlow and Keras on the MNIST dataset of 28x28 pixel images, evaluates it, and compares random predictions with the true labels.

## Features

- Loads MNIST through TensorFlow Datasets
- Normalizes pixel values to the range 0 to 1
- Builds and trains a Keras model
- Evaluates the model on training and test data
- Shows random predictions next to the actual labels

## Tech Stack

- **Language:** Python
- **Framework:** TensorFlow, Keras
- **Tools:** TensorFlow Datasets, Matplotlib, Jupyter

## Architecture

A single notebook, `digitrecognition.ipynb`: load and normalize data, build the model, train, evaluate, then predict.

## Getting Started

### Prerequisites

- Python 3
- Jupyter
- tensorflow, tensorflow-datasets, matplotlib

### Installation

```sh
git clone https://github.com/aprameyak/DigitRecognition.git
cd DigitRecognition
pip install jupyter tensorflow tensorflow-datasets matplotlib
```

### Usage

```sh
jupyter notebook digitrecognition.ipynb
```

Run the cells in order.

## License

MIT. See [LICENSE](LICENSE).
