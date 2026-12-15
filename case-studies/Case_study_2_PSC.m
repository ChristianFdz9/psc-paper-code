function solution = Case_study_2_PSC()
% CASE_STUDY_2_PSC
% PSC controller for the two-gene toggle switch.
% The initial distribution is loaded from PX0_CS2.mat, located next to this file.

%% Model and control parameters
nGene = 2;
Prot_mesh = [0 300 300; 0 300 300];
deltaT = 0.005;
R_constants = [10 100 10 1.0; 10 100 10 1.0];

N_SIM = 100;
w = 20;
targetPoint = [47 47];

% Four admissible ON/OFF combinations.
states = [0 0; 0 1; 1 0; 1 1];

% Kappa parameters.
theta_c = [40 40];
h_c = [4 4];
theta_i = [0.1 0.1];
h_i = [2 2];
max_x = Prot_mesh(:,2).';
eps_kappa = [0.01 0.01];
kappa = kappa_function(theta_c, h_c, theta_i, h_i, max_x, eps_kappa);

%% Initial distribution 
scriptDir = fileparts(mfilename('fullpath'));
initialFile = fullfile(scriptDir, 'PX0_CS2.mat');
if exist(initialFile, 'file') ~= 2
    error('Initial distribution file not found: %s', initialFile);
end
[PX, T0] = load_initial_distribution(initialFile);

%% Build the fixed numerical grid and the four control models
controlTimer = tic;
base = build_pide_base(nGene, Prot_mesh, deltaT, R_constants);

expectedSize = [numel(base.x{1}), numel(base.x{2})];
if ~isequal(size(PX), expectedSize)
    error('PX0_CS2.mat contains a %s distribution; expected a %d-by-%d matrix.', ...
        mat2str(size(PX)), expectedSize(1), expectedSize(2));
end

[~, targetIdx1] = min(abs(base.x{1} - targetPoint(1)));
[~, targetIdx2] = min(abs(base.x{2} - targetPoint(2)));
targetIdx = [targetIdx1 targetIdx2];

models = cell(4,1);
inputStates = zeros(4,2);
for s = 1:4
    inputStates(s,:) = kappa .* states(s,:);
    models{s} = build_control_model(base, inputStates(s,:));
end

%% PSC closed-loop control
in1 = zeros(N_SIM,1);
in2 = zeros(N_SIM,1);
costFunction = zeros(N_SIM,1);

for k = 1:N_SIM
    bestScore = -Inf;
    bestPX = [];
    bestState = 0;

    for s = 1:4
        PX_candidate = advance_distribution(PX, base, models{s}, w);
        score = psc_cost(PX_candidate, base.x, targetIdx);

        if score > bestScore
            bestScore = score;
            bestPX = PX_candidate;
            bestState = s;
        end
    end

    if bestState == 0
        error('PSC could not select a valid control action at step %d.', k);
    end

    PX = bestPX;
    in1(k) = inputStates(bestState,1);
    in2(k) = inputStates(bestState,2);
    costFunction(k) = bestScore;
end

elapsedTime = toc(controlTimer);
fprintf('Elapsed control time: %.3f seconds\n', elapsedTime);
fprintf('Final cost function value: %.10g\n',costFunction(end));

%% Plots
plot_inducer_dynamics(in1, in2, N_SIM);
plot_cost_function(costFunction);

figure('WindowStyle', 'docked');
mesh(base.X1, base.X2, PX);
xlabel('Protein 1');
ylabel('Protein 2');
zlabel('Probability');
title('Final joint probability distribution')
box on;

%% Return results
if isempty(T0)
    initialTime = 0;
else
    initialTime = T0(end);
end

solution.T = [initialTime; initialTime + N_SIM*w*base.deltaT];
solution.x = base.x;
solution.Xgrid = {base.X1, base.X2};
solution.PTX = PX;
solution.Inducers = [in1 in2];
solution.CostFunction = costFunction;
solution.ElapsedTime = elapsedTime;
end


function [PX0, T0] = load_initial_distribution(fileName)
% Reads the original solution structure from PX0_CS2.mat.
loaded = load(fileName);
if isfield(loaded, 'solution')
    data = loaded.solution;
else
    data = loaded;
end

if ~isstruct(data)
    error('PX0_CS2.mat must contain a solution structure with a PTX field.');
end

if isfield(data, 'PTX')
    PX0 = data.PTX;
elseif isfield(data, 'PX0')
    PX0 = data.PX0;
elseif isfield(data, 'PX')
    PX0 = data.PX;
else
    error('PX0_CS2.mat must contain solution.PTX (or PX0/PX).');
end

if iscell(PX0)
    PX0 = PX0{end};
end
if ~isnumeric(PX0) || isempty(PX0) || ~ismatrix(PX0)
    error('The initial probability distribution in PX0_CS2.mat is not a valid matrix.');
end
PX0 = double(PX0);

if isfield(data, 'T')
    T0 = data.T;
else
    T0 = [];
end
end


function base = build_pide_base(nGene, Prot_mesh, deltaT, R_constants)
base.nGene = nGene;
base.R = R_constants;
base.x = cell(nGene,1);
base.b = zeros(nGene,1);

for i = 1:nGene
    nPoints = Prot_mesh(i,3) + 1;
    base.x{i} = linspace(Prot_mesh(i,1), Prot_mesh(i,2), nPoints);
    base.b(i) = R_constants(i,2) / R_constants(i,3);
end

[base.X1, base.X2] = ndgrid(base.x{1}, base.x{2});
base.Xbar1 = base.x{1} .* exp(deltaT * R_constants(1,4));
base.Xbar2 = base.x{2} .* exp(deltaT * R_constants(2,4));
[base.Xbar1, base.Xbar2] = ndgrid(base.Xbar1, base.Xbar2);

base.deltaT = deltaT;
base.sumProteinDeg = sum(R_constants(:,4));

base.eX1 = exp(base.X1 ./ base.b(1));
base.eMinusX1 = exp(-base.X1 ./ base.b(1));
base.eX2 = exp(base.X2 ./ base.b(2));
base.eMinusX2 = exp(-base.X2 ./ base.b(2));

base.eX1(isinf(base.eX1)) = realmax;
base.eMinusX1(isinf(base.eMinusX1)) = realmax;
base.eX2(isinf(base.eX2)) = realmax;
base.eMinusX2(isinf(base.eMinusX2)) = realmax;
end


function model = build_control_model(base, I)
thetaLacI = 40;
thetaTetR = 40;
thetaAtc = 0.1;
thetaIptg = 0.1;
nuAtc = 2;
nuIptg = 2;
H = 4;
e1 = 0.1;
e2 = 0.1;

f1 = 1 / (1 + (I(1) / thetaAtc)^nuAtc);
f2 = 1 / (1 + (I(2) / thetaIptg)^nuIptg);

rho12 = thetaTetR^H ./ (thetaTetR^H + base.X2.^H .* f1);
rho21 = thetaLacI^H ./ (thetaLacI^H + base.X1.^H .* f2);

model.cx1 = rho12 + e1 * (1 - rho12);
model.cx2 = rho21 + e2 * (1 - rho21);

sumKmCx = base.R(1,1) .* model.cx1 + base.R(2,1) .* model.cx2;
model.explicitDenominator = 1 + ...
    (sumKmCx - base.sumProteinDeg) .* base.deltaT;
end


function PX = advance_distribution(PXin, base, model, nSteps)
normalizer = PXin;
for i = 1:base.nGene
    normalizer = trapz(base.x{i}, normalizer);
end
PX = PXin ./ normalizer;

for j = 1:nSteps
    PXbar = interpn(base.X1, base.X2, PX, base.Xbar1, base.Xbar2);
    PXbar(isnan(PXbar)) = 0;

    integral1 = base.R(1,1) / base.b(1) .* base.eMinusX1 .* ...
        cumtrapz(base.x{1}, base.eX1 .* model.cx1 .* PX, 1);
    integral2 = base.R(2,1) / base.b(2) .* base.eMinusX2 .* ...
        cumtrapz(base.x{2}, base.eX2 .* model.cx2 .* PX, 2);
    Lix = integral1 + integral2;

    PX = (PXbar + base.deltaT .* Lix) ./ model.explicitDenominator;

    PX(end,:) = 0;
    PX(:,end) = 0;

    normalizer = PX;
    for i = 1:base.nGene
        normalizer = trapz(base.x{i}, normalizer);
    end
    PX = PX ./ normalizer;
end
end


function score = psc_cost(PX, x, targetIdx)
M1 = sum(PX, 2);
M1 = M1 ./ trapz(x{1}, M1);
M1 = M1 ./ max(M1);

M2 = sum(PX, 1);
M2 = M2 ./ trapz(x{2}, M2);
M2 = M2 ./ max(M2);

score = M1(targetIdx(1)) + M2(targetIdx(2));
end


function kappa = kappa_function(theta_c, h_c, theta_i, h_i, max_x, eps_kappa)
n = numel(theta_c);
if any([numel(h_c), numel(theta_i), numel(h_i), ...
        numel(max_x), numel(eps_kappa)] ~= n)
    error('All kappa input vectors must have the same length.');
end

Ivals = logspace(-2, 6, 5000);
kappa = zeros(1,n);

for i = 1:n
    K = theta_c(i);
    H = h_c(i);
    Z = max_x(i);
    theta = theta_i(i);
    mu = h_i(i);
    target = 1 - eps_kappa(i);

    f = @(I) K^H ./ (K^H + Z^H ./ (1 + (I ./ theta).^mu));
    fValues = f(Ivals);
    idx = find((fValues(1:end-1) - target) .* ...
               (fValues(2:end) - target) < 0, 1, 'first');

    if isempty(idx)
        error('Could not bracket the kappa solution for component %d.', i);
    end
    kappa(i) = fzero(@(I) f(I) - target, [Ivals(idx), Ivals(idx+1)]);
end
end


function plot_inducer_dynamics(in1, in2, N_SIM)
t = linspace(0, 10, N_SIM + 1);
figure('WindowStyle', 'docked');
stairs(t, [in1; in1(end)], 'c--', 'LineWidth', 2);
hold on;
stairs(t, [in2; in2(end)], 'Color', [1 0 1], 'LineWidth', 2);
ylabel('$I$', 'Interpreter', 'latex', 'FontWeight', 'bold');
xlabel('$\tau$', 'Interpreter', 'latex', 'FontWeight', 'bold');
title('Inducer dynamics')
legend({'$I_1$', '$I_2$'}, 'Interpreter', 'latex', ...
     'NumColumns', 2, 'Location', 'northeast');
box on;
hold off;
end


function plot_cost_function(costFunction)
t = linspace(0, 10, numel(costFunction));
figure('WindowStyle', 'docked');
plot(t, costFunction, 'Color', [0 0.4470 0.7410], 'LineWidth', 3);
ylabel('$J(p_\mathbf{u})$', 'Interpreter', 'latex', ...
     'FontWeight', 'bold');
xlabel('$\tau$', 'Interpreter', 'latex', ...
     'FontWeight', 'bold');
title('Cost function evolution')
box on;
end
