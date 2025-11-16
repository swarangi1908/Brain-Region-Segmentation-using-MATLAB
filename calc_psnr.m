function [psnr_val, mse] = calc_psnr(ref, test)
ref = im2double(ref);
test = im2double(test);

if ~isequal(size(ref), size(test))
    test = imresize(test, size(ref));
end

diff = ref - test;
mse = mean(diff(:).^2);

if mse == 0
    psnr_val = Inf;
else
    psnr_val = 20 * log10(1 / sqrt(mse));
end
end
