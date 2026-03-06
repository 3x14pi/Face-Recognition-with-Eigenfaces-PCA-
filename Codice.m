clearvars; close all; clc;

load('ORL_FaceDataSet.mat');
if ~exist('ORL_FaceDataSet', 'var')
    error('Variabile ORL_FaceDataSet non trovata nel file .mat');
end
A = ORL_FaceDataSet; % Immagini del dataset ORL

% Parametri principali
numEigenfaces = 100;    % Numero di eigenfaces da utilizzare
faceSize = [112, 92];   % Dimensione immagini
num_img = 330;          % Numero immagini usate in addestramento

% Controlli consistenza
total_images = size(A, 3);
if num_img > total_images
    error('num_img (%d) supera il numero di immagini disponibili (%d).', num_img, total_images);
end

%%%%%%%%% Addestramento %%%%%%%%%%%%
[projectedFaces, selectedEigenVectors, img_mean] = trainer(A, numEigenfaces, num_img);
%%%%%%%%% Fine Addestramento %%%%%%%

% Soglia automatica: distribuzione delle distanze nearest-neighbor nel training set
G = sum(projectedFaces.^2, 1);
D2 = G' + G - 2 * (projectedFaces' * projectedFaces);
D2 = max(D2, 0);
D2(1:size(D2,1)+1:end) = inf; % ignora diagonale
nn_dist = sqrt(min(D2, [], 2));
threshold = median(nn_dist) + 3 * std(nn_dist);

%%%%%%%%%%%%%%%% Test 1: volto presente nel database %%%%%%%%%%%%%%%
num_img_test = 150; % deve essere <= num_img
if num_img_test > num_img
    error('num_img_test (%d) deve essere <= num_img (%d).', num_img_test, num_img);
end

test_image = A(:, :, num_img_test);
test_image = imresize(test_image, faceSize);
[index, min_distance] = test(test_image, selectedEigenVectors, projectedFaces, img_mean);

figure;
subplot(1, 2, 1);
imshow(test_image, []);
title(sprintf('Test image (index %d)', num_img_test));
subplot(1, 2, 2);
imshow(A(:, :, index), []);
title(sprintf('Nearest training image (index %d)', index));

if min_distance <= threshold
    fprintf('TEST 1: volto riconosciuto (match index = %d), distanza = %.6e\n', index, min_distance);
else
    fprintf('TEST 1: volto NON riconosciuto, distanza = %.6e\n', min_distance);
end

%%%%%%%%%%%%%%%% Test 2: volto con rumore %%%%%%%%%%%%%%%
noise = 0.10; % rumore additivo costante su scala [0,1]
test_image_norm = double(test_image) / 255;
test_image_noisy = test_image_norm + noise;
test_image_noisy = max(0, min(test_image_noisy, 1)); % clamp corretto in [0,1]

[index_noisy, min_distance_noisy] = test(test_image_noisy, selectedEigenVectors, projectedFaces, img_mean);

figure;
subplot(1, 2, 1);
imshow(test_image_noisy, []);
title('Noisy test image');
subplot(1, 2, 2);
imshow(A(:, :, index_noisy), []);
title(sprintf('Nearest training image (index %d)', index_noisy));

if min_distance_noisy <= threshold
    fprintf('TEST 2: volto rumoroso riconosciuto (match index = %d), distanza = %.6e\n', index_noisy, min_distance_noisy);
else
    fprintf('TEST 2: volto rumoroso NON riconosciuto, distanza = %.6e\n', min_distance_noisy);
end

%%%%%%%%%%%%%%%% Test 3: immagine esterna (Lena) %%%%%%%%%%%%%%%
test_image_lena = imread('lena_gray_256.tif');
test_image_lena = imresize(test_image_lena, faceSize);
[index_lena, min_distance_lena] = test(test_image_lena, selectedEigenVectors, projectedFaces, img_mean);

if min_distance_lena <= threshold
    fprintf('TEST 3: Lena riconosciuta come volto del database (match index = %d), distanza = %.6e\n', index_lena, min_distance_lena);
else
    fprintf('TEST 3: Lena NON presente nel database, distanza = %.6e\n', min_distance_lena);
end

fprintf('Soglia usata: %.6e\n', threshold);
