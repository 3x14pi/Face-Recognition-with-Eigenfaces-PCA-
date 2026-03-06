%%%%%% Programma di addestramento %%%%%%%%%

function [projectedFaces,selectedEigenVectors,img_mean]=trainer(A,numEigenfaces,num_img)
B=A(:,:,1:num_img); % Memorizzo le immagini in una nuova matrice
B=double(B); % trasformo i dati in double
img = reshape(B, size(B, 1) * size(B, 2), size(B, 3)); % 'vettorizzo' le immagini

% Calcolo della media delle immagini
img_mean = mean(img, 2);
% Centratura dei dati
img_centered = img - img_mean;

% Matrice piccola (num_img x num_img) per PCA efficiente
X = img_centered' * img_centered;

% SVD: i valori singolari determinano l'ordinamento delle componenti
[~, S, V] = svd(X, 'econ');
singVals = diag(S);
[~, Indices] = sort(singVals, 'descend');
V = V(:, Indices);

% Relazione tra autovettori di X e autovettori della covarianza grande
%eigenfaces non normalizzate
allEigenVectors = img_centered * V;

% Normalizzazione robusta degli autovettori
norms = vecnorm(allEigenVectors, 2, 1);
valid = norms > eps;
allEigenVectors(:, valid) = allEigenVectors(:, valid) ./ norms(valid);
allEigenVectors = allEigenVectors(:, valid);

% Numero effettivo di eigenfaces selezionabili
maxEigenfaces = min(numEigenfaces, size(allEigenVectors, 2));
selectedEigenVectors = allEigenVectors(:, 1:maxEigenfaces);

% Proiezione dei volti di addestramento sugli autovettori selezionati
projectedFaces = selectedEigenVectors' * img_centered;

%%%%%%%%%% Fine Addestramento %%%%%%%%%%%%%%%%%%
end
