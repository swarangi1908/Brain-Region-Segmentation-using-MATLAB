function [AC, SE, SPE] = per_metric(pred_mask, true_mask)
pred = logical(pred_mask);
gt = logical(true_mask);

TP = sum(pred(:) & gt(:));
TN = sum(~pred(:) & ~gt(:));
FP = sum(pred(:) & ~gt(:));
FN = sum(~pred(:) & gt(:));

AC  = (TP + TN) / (TP + TN + FP + FN + eps);
SE  = TP / (TP + FN + eps);
SPE = TN / (TN + FP + eps);
end
