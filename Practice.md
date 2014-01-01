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
```batchsize = 100;  
learning_rate = 0.1;   
momentum = 0.9;  
numhid1 = 50;         % number of neurons in upper hidden layer  
numhid2 = 200;        % number of neurons in lower hidden layer  
init_wt = 0.01;       % standard deviation of Gaussian pdf from which to sample initial weights```  
the error, measured by cross entropy on the validation set, is **3.6**.  

#### Initial weights
Because gradient descent finds the local minimum with respect to weights, initial weights are important. In this network, initial weights are randomly sampled from a Gaussian probability distribution with zero mean, and a programmer-defined standard deviation, denoted `init_wt`.  

With  
	 batchsize = 100;   
	 learning_rate = 0.1;
	 momentum = 0.9;
	 numhid1 = 50; 
	 numhid2 = 200;
	 init_wt = 0.3;


	batchsize = 100; hidden layers contain directed cycle(s)
	learning_rate = 0.1;creates complex dynamics, making them difficult to train (convergence issues?)
	momentum = 0.9;lots of interest at the moment in finding efficient ways of training recurrent neural nets
	numhid1 = 50;because v powerful if can be trained
	numhid2 = 200;also because more biologically realistic
	init_wt = 0.3;
  
the cross entropy is **2.83**.  

Optimal init_wt was 0.3, 30 times higher than default value. It seems that there are some deeper bowls (or to use the wiki's colloquial term, 'craters') in the error function a little further away from origin than 0.01 std dev can reach. 

With `init_wt = 1`, final CE was bad, so it seems there are just lots of bowls of varying depth, and possibly they start getting shallower past a certain distance from the origin. Interesting to see that the higher init_wt, the higher the initial CE, so extreme weight values yield bad results on average.  

#### Learning rate
The learning rate is the extent to which the weights are updated in the direction given by the partial derivatives estimated on the current mini batch. A high value can speed up convergence by bringing the weights to the bottom of the bowl with greater strides. But towards the end of training, the risk is skipping past the minimum and oscillating around it. 

With  
`batchsize = 100;`  
`learning_rate = {0.6, 0.2, 0.1, 0.05};`  
`momentum = 0.9;`  
`numhid1 = 50;`   
`numhid2 = 200;`  
`init_wt = 0.4;`  
[...]  
`if this_chunk_CE < 4.5`  
`    learning_rate = 0.2;`  
`end`  
`if this_chunk_CE < 2.9`  
`    learning_rate = 0.1;`  
`end`  
`if this_chunk_CE < 2.8`  
`    learning_rate = 0.05;`  
`end`  
the cross entropy is **2.746**.  
  

#### Momentum
...

#### Batchsize
...

#### Number of Neurons
...

