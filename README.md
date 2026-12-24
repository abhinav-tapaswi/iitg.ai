Name - Abhinav Tapaswi

Roll no. - 260106001

Overview of the solution- 

Task - 1

I will guide you through all the important phases of the machine learning pipeline-

1. Cleaning the data - Cleaning the data from missing, unstructured, incorrect and outlier values.
   
   a. Removing duplicate ids
   
   b. Correctly categorizing time and imputing its missing value with the most dominant class
   
   c. Calculating result of chess games with no result using python-chess module and categorizing results (I have assumed that draw can be claimed in case of 3-fold repetition or 50-moves rule being valid
   
   d. Correctly calculating all num_moves using moves_uci
   
   e. Making labels error-free - There are many labels in the dataset which contain an extra question mark inside them, which would give an issue in model training. There are also some significant outliers in labels, which contain invalid or inaccurate value
   
3. Feature Engineering - engineering 124 extra features from the features given to us for better understanding:
- the tactics
- the opening
- the middle game
- the defense
- the playing style
- the familiarity of moves being played among different players
3. TF-IDF (Term Frequency - Inverse Document Frequency) - TF-IDF is being applied to the data to understand:  
- the importance of each move being made  
- the importance of pairs of moves that are being made  
- the importance of the move with respect to the position that it has been played in  
- the importance of opening moves  
- the importance of 'san' moves from correctly splitting 'moves_san'
- the importance of moves played by a single person, not total moves
I have created 8 features that contain information related to TF-IDF and then used them in a TF-IDF vectorizer for creating TF-IDF matrices to understand the importance of each move. I have intentionally kept TF-IDF to be sparse for better memory efficiency as in dense way, it would spike up memory
4. Scaling the data- As we are applying neural networks, it will happen that it will give more importance to numerical data with a higher value than with a lower value. Therefore, some features will be rendered less important than others. To avoid this, we have used StandardScaler, which assumes a Gaussian distribution
5. Making the model - Now comes the most complex part of the whole pipeline
- 132 numerical features + 8 TF-IDF groups (174,958 sparse vocabulary dimensions) would be concatenated to 384 neurons (128 numerical and 256 TF-IDF dimensions)
- TF-IDF would be converted using 8 EmbeddingBags to 256 dimensions
- then the total 384 neurons would be passed through a neural network containing one hidden layer of 96 neurons to output of 24 logits- 12 for white_elo and 12 for black_elo
- Median of 12 logits for white_elo will give the white_elo prediction for the neural network, and similarly for the black_elo
- I have used an ensemble of 16 neural networks, in which the final prediction is the mean of the median ELOs calculated by the 16 neural networks
- These 16 neural networks are trained on different random seeds and hyperparameters
  
** I have stored the ensemble models in an ensemble_models folder in task1. If you rerun the whole program, then the .pt files inside the ensemble_models folder will get deleted and regenerated. If you want to analyze the originally generated .pt files, you should look at the bottom of the IPython notebook. There, it is written for prediction. But you will need to individually execute all the required functions including the StandardScaler function as it requires the processed training dataset.**

Task 2 -
Chess Bot - Our objective was to develop an autonomous chess-playing bot that could receive a chess position and return the best possible legal move without using a chess engine or any online services.

Using the FEN input, I generated legal moves using the python-chess module. Then I did initial position evaluation to find a safe fallback move and immediate checkmate. Then it got iteratively deeper. Then I applied Negamax and Alpha-Beta pruning to search moves efficiently. Then I applied Quiescence search to resolve unstable tactical positions. In the end I found the best legal move possible, returning the UCI notation within the time limit. 

   
