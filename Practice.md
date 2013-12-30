Guides you through how to play with DeepLearnNLP to increase performance and see what it has learned.  

Step 1: Get DeepLearnNLP up and running  
Step 2: Play with DeepLearnNLP's parameters to increase performance  
Step 3: See what DeepLearnNLP has learned (you might just want to skip to this)  

### Step 1: Get DeepLearnNLP up and running
Note: You need to have Matlab installed. Matlab isn't open source, which isn't cool, so I will try to get a python equivalent working
- pull the DeepLearnNLP repo  
- check out the raw data: the sentences are chopped up into 4-word phrases which are used to train the network to predict the 4-th word in a phrase  
- open data.m  
- typing `load data.mat` into your matlab/octave terminal organises the raw data  
- `fieldnames(data)` provides access to the processed data files  
- `data.vocab` prints the (admittedly limited!) vocabulary that the network is to be trained on  
- `[train_x, train_t, valid_x, valid_t, test_x, test_t, vocab] = load_data(100)` pre-processes the data: loads the data, separates it into inputs and target, and makes mini-batches of size 100 for the training set  
- you can now start training the network! `model = train(k)` will train the network for k epochs, and assign the result to `model`  


### Step 2: Play with DeepLearnNLP's parameters to increase performance
Note 1: You can tweak yourself each of the parameters mentioned by modifying train.m  
Note 2: Each tweak mentioned below is (to the best of my knowledge) the optimal tweak, found as the result of trial and error  
Note 2: The comments below assume knowledge equivalent to the contents of the [wiki intro] (https://github.com/HoldenCaulfieldRye/DeepLearnNLP/wiki/Intro)  

#### default parameter values
With  
`batchsize = 100;
learning_rate = 0.1; 
momentum = 0.9;
numhid1 = 50;         % number of neurons in upper hidden layer
numhid2 = 200;        % number of neurons in lower hidden layer
init_wt = 0.01;       % standard deviation of Gaussian pdf from which to sample initial weights`
the error, measured by cross entropy on the validation set, is **3.6**.  

#### Initial weights
Because gradient descent finds the local minimum with respect to weights, initial weights are important. In this network, initial weights are randomly sampled from a Gaussian probability distribution with zero mean, and a programmer-defined standard deviation, denoted `init_wt`.

With
`batchsize = 100; 
learning_rate = 0.1;
momentum = 0.9;
numhid1 = 50; 
numhid2 = 200;
init_wt = 0.3;`
the cross entropy is **2.83**.

Optimal init_wt was 0.3, 30 times higher than default value. It seems that there are some deeper bowls (or to use the wiki's colloquial term, 'craters') in the error function a little further away from origin than 0.01 std dev can reach. 

With `init_wt = 1`, final CE was bad, so it seems there are just lots of craters of varying depth, and possibly they start getting shallower past a certain distance from the origin. Interesting to see that the higher init_wt, the higher the initial CE, so extreme weight values yield bad results on average.  

#### Learning rate
...

#### Momentum
...

#### Batchsize
...

#### Number of Neurons
...



### Step 3: See what DeepLearnNLP has learned
#### Words as Vectors
In order to learn the relationships between words, the first hidden layer turns them into multi-dimensional vectors, for which each dimension represents a characteristic. As the network's performance rises, locally optimal characteristics are chosen, without any human interference. The similarity between words can then be measured as the Euclidean distance between their vector counterparts.  
This is similar to - though of course much less elaborate than - Google's [word2vec] (https://code.google.com/p/word2vec/) open-source deep learning tool, described in [this] (http://gigaom.com/2013/08/16/were-on-the-cusp-of-deep-learning-for-the-masses-you-can-thank-google-later/) Gigaom article.  

`display_nearest_words()` can be used to get an idea of the vector space created by DeepLearnNLP.  
For example, ...

#### Predicting the Next Word
The machine learning task is to predict the 4th word in a phrase, given the first 3 words. I personally find the means with which this task is achieved more interesting than the end, but it's still interesting to look at the resulting performance.

`predict_next_word() can be used to evaluate the performance.`

