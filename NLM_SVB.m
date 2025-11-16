function denoised = NLM_SVB(img, patchHalf, searchHalf, sigmaEst, h)
% Simple Non-Local Means denoiser
img = im2double(img);
[M, N] = size(img);

pad = patchHalf + searchHalf;
padded = padarray(img, [pad pad], 'symmetric');
denoised = zeros(M,N);

for i = 1:M
    for j = 1:N
        pi = i + pad;
        pj = j + pad;

        ref = padded(pi-patchHalf:pi+patchHalf, pj-patchHalf:pj+patchHalf);
        ref = ref(:);

        i1 = pi - searchHalf; i2 = pi + searchHalf;
        j1 = pj - searchHalf; j2 = pj + searchHalf;

        wsum = 0; val = 0;

        for si = i1:i2
            for sj = j1:j2
                patch = padded(si-patchHalf:si+patchHalf, sj-patchHalf:sj+patchHalf);
                d2 = sum((ref - patch(:)).^2);
                w = exp(-max(d2 - 2*sigmaEst^2,0)/(h^2));
                wsum = wsum + w;
                val = val + w * padded(si, sj);
            end
        end
        denoised(i,j) = val / max(wsum,eps);
    end
end

denoised = min(max(denoised,0),1);
end
