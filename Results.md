

### Step 3: See what DeepLearnNLP has learned
#### Words as Vectors
In order to learn the relationships between words, the first hidden layer turns them into multi-dimensional vectors, for which each dimension represents a characteristic. As the network's performance rises, locally optimal characteristics are chosen, without any human interference. The similarity between words can then be measured as the Euclidean distance between their vector counterparts.  
This is similar to - though of course much less elaborate than - Google's [word2vec] (https://code.google.com/p/word2vec/) open-source deep learning tool, described in [this] (http://gigaom.com/2013/08/16/were-on-the-cusp-of-deep-learning-for-the-masses-you-can-thank-google-later/) Gigaom article.  

`display_nearest_words()` can be used to get an idea of the vector space created by DeepLearnNLP.  
For example, ...

#### Predicting the Next Word
The machine learning task is to predict the 4th word in a phrase, given the first 3 words. I personally find the means with which this task is achieved more interesting than the end, but it's still interesting to look at the resulting performance.

`predict_next_word() can be used to evaluate the performance.`
