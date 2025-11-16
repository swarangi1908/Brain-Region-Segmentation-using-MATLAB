clc; clear; close all;

cd n_images
[J,P] = uigetfile('*.*','select the image');
if ~ischar(J)
    error('No image selected.');
end
I = imread(fullfile(P,J));
cd ..;

if size(I,3)>1
    I = rgb2gray(I);
end
I = imresize(I,[224,224]);

rng(0);
N = rand(size(I));
sigma = 1/255;
I = im2double(I);
nimg = I + sigma .* N;

figure;
subplot(2,2,1), imshow(I); title('Original Image');
subplot(2,2,2), imshow(nimg); title('Noisy Image');

tmp = sort(nimg(1:2:end)-nimg(2:2:end));
n = floor(numel(I)*0.001);
if n<1, n=1; end
EstSigma = std2(tmp(1:end-n));

den = NLM_SVB(nimg, 5, 10, EstSigma, 0.1);

subplot(2,2,3), imshow(den); title('Denoised Image');

[psnr_val, mse] = calc_psnr(I, den);
fprintf('PSNR = %.4f dB, MSE = %.6e\n', psnr_val, mse);


if exist('net_new2.mat','file')
    S = load('net_new2.mat');
    if isfield(S,'net_new2')
        try
            C2 = semanticseg(im2uint8(den), S.net_new2);
        catch
            warning('semanticseg failed. Using kmeans fallback.');
            C2 = fallback_kmeans_seg(im2uint8(den),4);
        end
    else
        C2 = fallback_kmeans_seg(im2uint8(den),4);
    end
else
    warning('No segmentation network found — using kmeans fallback.');
    C2 = fallback_kmeans_seg(im2uint8(den),4);
end

if isa(C2,'categorical')
    tbl = double(C2);
else
    tbl = double(C2);
    C2 = categorical(tbl);
end

mask = zeros(size(den));
mask(tbl == 3) = 1;

SE = strel('octagon',12);
XF = imclose(mask, SE);

subplot(2,2,4), imshow(XF .* den, []); title('Detected Region');

try
    B2 = labeloverlay(im2uint8(den), C2, 'Transparency', 0.5);
    figure, imshow(B2), title('Detected Image');
catch
    figure, imshow(im2uint8(den)); hold on;
    h = imagesc(tbl); set(h,'AlphaData',0.25);
    colormap jet;
end

cd manual
maskname = strcat(J(1), '-m.jpg');

if exist(maskname,'file')
    K = imread(maskname);
else
    [~,base,~] = fileparts(J);
    K = imread([base '-m.jpg']);
end
cd ..;

K = imresize(K, size(den));
if size(K,3)>1, K = rgb2gray(K); end
K = im2bw(im2double(K), 0.5);

[AC, SEv, SPE] = per_metric(XF, K);
fprintf('\nAccuracy = %.4f\nSensitivity = %.4f\nSpecificity = %.4f\n', AC, SEv, SPE);
