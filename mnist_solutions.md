MNIST with R Keras (solutions)
================
Tuomo Nieminen
May 4, 2018

-   [MNIST Data](#mnist-data)
    -   [Load the MNIST data](#load-the-mnist-data)
    -   [Explore the data](#explore-the-data)
    -   [Reshaping](#reshaping)
    -   [Train and test split](#train-and-test-split)
-   [Neural Network Model for Classification](#neural-network-model-for-classification)
    -   [Define the structure for a neural network](#define-the-structure-for-a-neural-network)
    -   [Compile the model](#compile-the-model)
    -   [Train the model](#train-the-model)
-   [Model Performance](#model-performance)
    -   [Training history](#training-history)
    -   [Predicting](#predicting)
    -   [Confusion matrix](#confusion-matrix)
    -   [Accuracy](#accuracy)

MNIST Data
==========

### Load the MNIST data

Load the mnist dataset as `X` and `y` r-objects.

``` r
library(keras)

mnist <- dataset_mnist()
X <- mnist$train$x
y <- mnist$train$y
```

### Explore the data

Explore the objects with `str()` or other suitable R commands. What are their dimensionalities?

``` r
str(X) # images (n, 28, 28)
```

     int [1:60000, 1:28, 1:28] 0 0 0 0 0 0 0 0 0 0 ...

``` r
str(y) # labels (n)
```

     int [1:60000(1d)] 5 0 4 1 9 2 1 3 1 4 ...

Distribution of labels

``` r
table(y)
```

    y
       0    1    2    3    4    5    6    7    8    9 
    5923 6742 5958 6131 5842 5421 5918 6265 5851 5949 

Plot a random sample of 16 images in grey scale using the `image()` function.

``` r
par(mfrow = c(4, 4), mar = c(0,0,0,0), yaxt = "n", xaxt = "n")

for(i in sample(1:nrow(X), 16))
  image(X[i, , ], col = grey(seq(1,0, length = 256)))
```

![](mnist_solutions_files/figure-markdown_github/unnamed-chunk-4-1.png)

### Reshaping

Reshape both the X and the y arrays by collapsing X into a matrix and by expanding y to a hot-one encoded matrix.

``` r
X_ <- array_reshape(X, c(nrow(X), 784)) # reshape X to (n, 784) matrix
X_ <- X_ / 255 # rescale to 0...1
y_ <- to_categorical(y) # hot-one encode y
```

Now look at the first couple observations in `y_`. What is the format of the labels? What is hot-one encoding?

``` r
colnames(y_) <- 0:9
head(y_) %>% knitr::kable()
```

|    0|    1|    2|    3|    4|    5|    6|    7|    8|    9|
|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|
|    0|    0|    0|    0|    0|    1|    0|    0|    0|    0|
|    1|    0|    0|    0|    0|    0|    0|    0|    0|    0|
|    0|    0|    0|    0|    1|    0|    0|    0|    0|    0|
|    0|    1|    0|    0|    0|    0|    0|    0|    0|    0|
|    0|    0|    0|    0|    0|    0|    0|    0|    0|    1|
|    0|    0|    1|    0|    0|    0|    0|    0|    0|    0|

### Train and test split

Split the data into train and test sets

``` r
n <- nrow(X_)
train_indices <- sample(1:n, n*0.8)

x_train <- X_[train_indices , ]
y_train <- y_[train_indices, ]

x_test <- X_[-train_indices , ]
y_test <- y_[-train_indices, ]
```

Neural Network Model for Classification
=======================================

### Define the structure for a neural network

Use the Keras sequential model to define a neural network model. The input shape is (n, 784).

``` r
model <- keras_model_sequential() 
model %>% 
  layer_dense(input_shape = c(784), units = 64, activation = 'relu') %>% 
  layer_dense(units = 10, activation = 'softmax')
```

### Compile the model

Define the loss function and the optimizer algorithm.

``` r
model %>% compile(
  loss = 'categorical_crossentropy',
  optimizer = optimizer_sgd(),
  metrics = c('accuracy')
)
```

### Train the model

Train the model on 20 epochs by inputting data in batches of 480 observations.

``` r
history <- model %>% fit(
  x_train, y_train, 
  epochs = 20, 
  batch_size = 480, 
  validation_data = list(x_test, y_test),
  verbose = 2
)
```

Model Performance
=================

### Training history

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3844
     val_acc: 0.8924
        loss: 0.3784
         acc: 0.8964 

``` r
plot(history)
```

![](mnist_solutions_files/figure-markdown_github/unnamed-chunk-12-1.png)

### Predicting

Use the model to predict labels on the test data.

``` r
predicted_proba <- model %>% predict(x_test)
knitr::kable(head(predicted_proba))
```

|           |           |           |           |           |           |           |           |           |           |
|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
|  0.0002314|  0.9577513|  0.0033874|  0.0139407|  0.0009259|  0.0046687|  0.0013819|  0.0023597|  0.0116568|  0.0036959|
|  0.0001433|  0.0006728|  0.0010477|  0.9910957|  0.0000012|  0.0038183|  0.0000087|  0.0002176|  0.0027426|  0.0002520|
|  0.0008885|  0.0000316|  0.0060705|  0.0000157|  0.0079826|  0.0012944|  0.9802291|  0.0000293|  0.0013033|  0.0021548|
|  0.0006320|  0.0143131|  0.0062739|  0.0089613|  0.0011107|  0.0142603|  0.0007779|  0.0026563|  0.9168995|  0.0341148|
|  0.0021097|  0.0234135|  0.0023570|  0.0377637|  0.0208157|  0.0161193|  0.0020139|  0.2970137|  0.0682529|  0.5301405|
|  0.0042830|  0.0000048|  0.0350396|  0.0657482|  0.0000046|  0.0004540|  0.0000011|  0.8902773|  0.0023927|  0.0017946|

Convert both the probability predictions and the hot-one encoded test labels to vectors of label indeces.

``` r
predicted_label <- max.col(predicted_proba)
true_label <- max.col(y_test)
```

### Confusion matrix

A confusion matrix is a cross-tabulation of the true labels and the predicted labels.

``` r
confusion <- table(true_label, predicted_label)
confusion
```

              predicted_label
    true_label    1    2    3    4    5    6    7    8    9   10
            1  1106    0    3    4    3   10   10    1    9    1
            2     0 1264    9    5    2    4    3    5   15    1
            3    11   10  995   16   42    5   22   20   39    4
            4     5   11   38 1086    0   65    8   14   25   17
            5     1   13   10    1 1046    2   14    3    8   57
            6    24   13    8   49   20  908   26    3   37   18
            7     9    9   18    1   15   13 1092    0    5    1
            8    17   24   23    5   25    1    0 1117    4   45
            9     7   29   18   36   10   34   13    2 1069   29
            10    9    9    8   14   53   12    1   40    8 1026

### Accuracy

Accuracy is the proportion of correctly classified labels. Use the confusion martix to compute the accuracy. Compare it to the accurace reported in the history object.

``` r
acc <- sum(diag(confusion)) / sum(confusion)
acc
```

    [1] 0.8924167

``` r
history
```

    Trained on 48,000 samples, validated on 12,000 samples (batch_size=480, epochs=20)
    Final epoch (plot to see history):
    val_loss: 0.3844
     val_acc: 0.8924
        loss: 0.3784
         acc: 0.8964
