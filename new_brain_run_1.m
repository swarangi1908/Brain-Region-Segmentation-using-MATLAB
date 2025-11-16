clc 
clear all
close all;
cd n_images 
[J,P]=uigetfile('*.*','select the image');
I=imread(strcat(P,J));
cd ..
if size(I,3)>1
    I=rgb2gray(I);
end    
I=imresize(I,[224,224]);
rand('state',0);
N=rand(size(I));
sigma=1/255;
I=im2double(I);
nimg=I+sigma*N;
figure,subplot(221),imshow(uint8(I.*255));title('original Image');
subplot(222);imshow(uint8(nimg.*255));title('Noisy Image');
%=====
%%%% apply nlms filter for noise mitigation \
tmp = sort(nimg(1:2:end)-nimg(2:2:end));
n = floor(numel(I)*0.001);
EstSigma = std2(tmp(1:end-n));
[den]=NLM_SVB(nimg,5,10,EstSigma,0.1);
subplot(223);imshow(den);title('denoised Image');
[psnr_val mse]= calc_psnr(I,den)
%=== 
load net_new2;

C2=semanticseg(uint8(den.*255),net_new2); % categorial output of semantic 
tbl=(double(C2));
dxx=find(tbl==3);
x1=zeros(size(C2));
%R=skmath2((den.*255));
x1(dxx)=1;
SE = strel('octagon',12);
XF=imclose(x1,SE);
% XF=double(im2bw(x1+R));
subplot(224),imshow(XF.*den,[]);title('Detected Region')
B2=labeloverlay(den,C2,'Transparency',0.5);
figure,imshow(B2);title('Detected Image')

cd manual
str=strcat(J(1),'-m.jpg');
K=imread(str);
cd ..
K=imresize(K,size(den));
K=double(im2bw(K));
[AC,SE,SPE]=per_metric(XF,K)
