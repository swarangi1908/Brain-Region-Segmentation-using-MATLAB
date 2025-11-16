function u = TV_ROF_dual(f, lambda, niter)
if nargin < 3, niter = 200; end

tau = 0.125;
[rows,cols] = size(f);

px = zeros(rows,cols); 
py = zeros(rows,cols);

for k = 1:niter
    div_p = [px(:,1), px(:,2:end)-px(:,1:end-1)] + ...
            [py(1,:); py(2:end,:)-py(1:end-1,:)];

    u = f - lambda * div_p;

    ux = [u(:,2:end)-u(:,1:end-1), zeros(rows,1)];
    uy = [u(2:end,:)-u(1:end-1,:); zeros(1,cols)];

    px = px + tau * ux;
    py = py + tau * uy;

    denom = max(1, sqrt(px.^2 + py.^2));
    px = px ./ denom;
    py = py ./ denom;
end

div_p = [px(:,1), px(:,2:end)-px(:,1:end-1)] + ...
        [py(1,:); py(2:end,:)-py(1:end-1,:)];

u = f - lambda * div_p;
u = min(max(u,0), 1);
end
