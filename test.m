%%%%%%% Programma Test riconoscimento di 1 volto %%%%%

function [index,min_distances]=test(test_image,selectedEigenVectors,projectedFaces,img_mean)

% 'Vettorizzazione' dell'immagine di test
test_image_vector = double(test_image(:));

if size(selectedEigenVectors, 1) ~= numel(test_image_vector)
    error('Dimensione immagine di test incompatibile con lo spazio eigenfaces.');
end
if size(selectedEigenVectors, 1) ~= numel(img_mean)
    error('img_mean incompatibile con selectedEigenVectors.');
end

% Centratura dell'immagine di test
test_image_centered = test_image_vector - img_mean;

% Proiezione dell'immagine di test sullo spazio delle facce
test_image_projected = selectedEigenVectors' * test_image_centered;

% Calcolo delle distanze euclidee tra l'immagine di test proiettata e le immagini di proiezione
distances = sqrt(sum((projectedFaces - test_image_projected).^2, 1));

% Trova l'immagine più simile (minima distanza) nel database
   [min_distances, index] = min(distances);
end
