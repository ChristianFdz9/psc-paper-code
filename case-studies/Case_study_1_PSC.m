function solution = Case_study_1_PSC()
% CASE_STUDY_1_PSC
% PSC controller for Case Study 1 with one inducer.
% PX0_CS1.mat must be in the same folder as this file.

%% Model and control settings
nGene = 2;
Prot_mesh = [0 300 300; 0 300 300];
deltaT = 0.005;
R_constants = [11 100 8.40 1.0; 9 80 8.40 1.0];

N_SIM = 800;
W = 10;

% One input with OFF and ON actions.
states = [0; 1];

theta_c = 30;
h_c = 4;
theta_i = 0.1;
h_i = 2;
eps_kappa = 0.01;
max_x = Prot_mesh(2,2);
kappa = kappa_function(theta_c,h_c,theta_i,h_i,max_x,eps_kappa);

%% Initial distribution
scriptDir = fileparts(mfilename('fullpath'));
initialFile = fullfile(scriptDir,'PX0_CS1.mat');
if exist(initialFile,'file') ~= 2
    error('PX0_CS1.mat must be in the same folder as Case_study_1_PSC.m.');
end
[PX,T0] = load_initial_distribution(initialFile);

expectedSize = [Prot_mesh(1,3)+1, Prot_mesh(2,3)+1];
if ~isequal(size(PX),expectedSize)
    error('PX0_CS1 has size %s; expected %d-by-%d.', ...
        mat2str(size(PX)),expectedSize(1),expectedSize(2));
end
if any(~isfinite(PX(:))) || any(PX(:)<0)
    error('PX0_CS1 contains non-finite or negative values.');
end

%% Build the fixed PIDE model and the two candidate-input models
controlTimer = tic;
base = build_pide_base(nGene,Prot_mesh,deltaT,R_constants);

if size(PX,1)<160 || size(PX,2)<130
    error('The original CS1 cost requires a distribution of at least 160-by-130.');
end
costWeights = build_cost_weights(size(PX));

models = cell(numel(states),1);
inputLevels = kappa.*states;
for s = 1:numel(states)
    models{s} = build_control_model(base,inputLevels(s));
end

PX = normalize_pdf(PX,base.x);
costFunction = zeros(N_SIM+1,1);
costFunction(1) = CS1_cost(PX,costWeights);

%% PSC closed-loop control
I_applied = zeros(N_SIM,1);
actionIndex = zeros(N_SIM,1);

for k = 1:N_SIM
    bestScore = -Inf;
    bestPX = [];
    bestState = 0;

    for s = 1:numel(states)
        PX_candidate = advance_distribution(PX,base,models{s},W);
        score = CS1_cost(PX_candidate,costWeights);

        if score > bestScore
            bestScore = score;
            bestPX = PX_candidate;
            bestState = s;
        end
    end

    if bestState == 0 || isempty(bestPX)
        error('PSC could not select a valid control action at interval %d.',k);
    end

    PX = bestPX;
    I_applied(k) = inputLevels(bestState);
    actionIndex(k) = bestState;
    costFunction(k+1) = bestScore;
end

elapsedTime = toc(controlTimer);
Ts = W*base.deltaT;
finalTime = N_SIM*Ts;

fprintf('\nCase Study 1 - PSC\n');
fprintf('Elapsed control time: %.3f seconds\n',elapsedTime);
fprintf('Final cost function value: %.10g\n',costFunction(end));

%% Plots
plot_inducer_dynamics(I_applied,Ts);
plot_cost_function(costFunction,Ts);

figure('WindowStyle','docked');
mesh(base.X1,base.X2,PX);
xlabel('Protein 1');
ylabel('Protein 2');
zlabel('Probability');
title('Final joint probability distribution');
box on;

%% Return results
solution.T = [get_initial_time(T0); get_initial_time(T0)+finalTime];
solution.x = base.x;
solution.Xgrid = {base.X1,base.X2};
solution.PTX = PX;
solution.Inducer = I_applied;
solution.ActionIndex = actionIndex;
solution.CostFunction = costFunction;
solution.ElapsedTime = elapsedTime;
end


function [PX0,T0] = load_initial_distribution(fileName)
S = load(fileName);
T0 = [];

if isfield(S,'PX0_CS1')
    data = S;
    PX0 = S.PX0_CS1;
elseif isfield(S,'PX0')
    data = S;
    PX0 = S.PX0;
elseif isfield(S,'PX')
    data = S;
    PX0 = S.PX;
elseif isfield(S,'solution')
    data = S.solution;
elseif isfield(S,'PTX')
    data = S;
else
    error('PX0_CS1.mat must contain PX0_CS1, PX0, PX, PTX, or solution.PTX.');
end

if exist('PX0','var') ~= 1
    if isfield(data,'PTX')
        PX0 = data.PTX;
    elseif isfield(data,'PX0')
        PX0 = data.PX0;
    elseif isfield(data,'PX')
        PX0 = data.PX;
    else
        error('The data in PX0_CS1.mat do not contain a probability distribution.');
    end
end

if iscell(PX0)
    if numel(PX0)>=11
        PX0 = PX0{11};
    else
        error(['PX0_CS1.mat contains a PTX cell array with fewer than 11 entries. ', ...
               'The original CS1 code uses PTX{11}; alternatively save that ', ...
               'matrix directly as PX0_CS1.']);
    end
end

if ~isnumeric(PX0) || isempty(PX0) || ~ismatrix(PX0)
    error('The initial distribution in PX0_CS1.mat must be a numeric matrix.');
end
PX0 = double(PX0);
if isstruct(data) && isfield(data,'T')
    T0 = data.T;
end
end


function t0 = get_initial_time(T0)
if isempty(T0)
    t0 = 0;
else
    t0 = double(T0(end));
end
end


function base = build_pide_base(nGene,Prot_mesh,deltaT,R_constants)
base.nGene = nGene;
base.R = R_constants;
base.x = cell(nGene,1);
base.b = zeros(nGene,1);

for i = 1:nGene
    nPoints = Prot_mesh(i,3)+1;
    base.x{i} = linspace(Prot_mesh(i,1),Prot_mesh(i,2),nPoints);
    base.b(i) = R_constants(i,2)/R_constants(i,3);
end

[base.X1,base.X2] = ndgrid(base.x{1},base.x{2});
base.deltaT = deltaT;
xbar1 = base.x{1}*exp(base.deltaT*R_constants(1,4));
xbar2 = base.x{2}*exp(base.deltaT*R_constants(2,4));
[base.Xbar1,base.Xbar2] = ndgrid(xbar1,xbar2);
base.sumProteinDeg = sum(R_constants(:,4));

base.eX1 = exp(base.X1/base.b(1));
base.eMinusX1 = exp(-base.X1/base.b(1));
base.eX2 = exp(base.X2/base.b(2));
base.eMinusX2 = exp(-base.X2/base.b(2));
base.eX1(isinf(base.eX1)) = realmax;
base.eMinusX1(isinf(base.eMinusX1)) = realmax;
base.eX2(isinf(base.eX2)) = realmax;
base.eMinusX2(isinf(base.eMinusX2)) = realmax;
end


function model = build_control_model(base,IPTG)
thetaLacI = 32;
thetaTetR = 30;
thetaIptg = 0.1;
nuIptg = 2;
H = 4;
e1 = 0.1;
e2 = 0.1;

% The other promoter remains under its uninduced basal regulation.
rho12 = thetaTetR^H./(thetaTetR^H+base.X2.^H);
f2 = 1/(1+(IPTG/thetaIptg)^nuIptg);
rho21 = thetaLacI^H./(thetaLacI^H+base.X1.^H.*f2);

model.cx1 = rho12+e1*(1-rho12);
model.cx2 = rho21+e2*(1-rho21);
sumKmCx = base.R(1,1).*model.cx1 + base.R(2,1).*model.cx2;
model.explicitDenominator = 1 + ...
    (sumKmCx-base.sumProteinDeg)*base.deltaT;
end


function PX = advance_distribution(PXin,base,model,nSteps)
PX = normalize_pdf(PXin,base.x);
for j = 1:nSteps
    PXbar = interpn(base.X1,base.X2,PX,base.Xbar1,base.Xbar2);
    PXbar(~isfinite(PXbar)) = 0;

    Lix1 = base.R(1,1)/base.b(1).*base.eMinusX1.* ...
        cumtrapz(base.x{1},base.eX1.*model.cx1.*PX,1);
    Lix2 = base.R(2,1)/base.b(2).*base.eMinusX2.* ...
        cumtrapz(base.x{2},base.eX2.*model.cx2.*PX,2);

    PX = (PXbar+base.deltaT*(Lix1+Lix2))./model.explicitDenominator;
    PX(end,:) = 0;
    PX(:,end) = 0;
    PX = normalize_pdf(PX,base.x);
end
end


function PX = normalize_pdf(PX,x)
normalizer = PX;
for i = 1:numel(x)
    normalizer = trapz(x{i},normalizer);
end
if ~isfinite(normalizer) || normalizer<=0
    error('PIDE produced a non-positive or non-finite probability mass.');
end
PX = PX/normalizer;
end


function weights = build_cost_weights(pdfSize)
weights = zeros(pdfSize);
weights(60:160,1:25) = weights(60:160,1:25)+1;
weights(1:25,50:130) = weights(1:25,50:130)+1;
weights(1:60,1:50) = weights(1:60,1:50)-2;
end


function score = CS1_cost(PX,weights)
maxValue = max(PX(:));
if ~isfinite(maxValue) || maxValue<=0
    error('Cannot evaluate CS1 cost: the PDF maximum is non-positive or invalid.');
end
score = sum(weights(:).*PX(:))/maxValue;
end


function kappa = kappa_function(theta_c,h_c,theta_i,h_i,max_x,eps_kappa)
n = numel(theta_c);
if any([numel(h_c),numel(theta_i),numel(h_i), ...
        numel(max_x),numel(eps_kappa)]~=n)
    error('All kappa input vectors must have the same length.');
end
Ivals = logspace(-2,6,5000);
kappa = zeros(1,n);
for i = 1:n
    K = theta_c(i);
    H = h_c(i);
    Z = max_x(i);
    theta = theta_i(i);
    mu = h_i(i);
    target = 1-eps_kappa(i);
    f = @(I) K^H./(K^H+Z^H./(1+(I./theta).^mu));
    fValues = f(Ivals);
    idx = find((fValues(1:end-1)-target).*(fValues(2:end)-target)<0,1,'first');
    if isempty(idx)
        error('Could not bracket the kappa solution for component %d.',i);
    end
    kappa(i) = fzero(@(I) f(I)-target,[Ivals(idx),Ivals(idx+1)]);
end
end


function plot_inducer_dynamics(I,Ts)
N = numel(I);
timeEdges = (0:N)'*Ts;
figure('WindowStyle','docked');
set(gca, 'FontSize', 20, 'LineWidth', 1.5);
stairs(timeEdges,[I(:);I(end)],'LineWidth',2);
xlim([0,N*Ts]);
ylabel('$I$','Interpreter','latex','FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Inducer dynamic');
box on;
hold off;
end


function plot_cost_function(costFunction,Ts)
time = (0:numel(costFunction)-1)'*Ts;
figure('WindowStyle','docked');
plot(time,costFunction,'Color',[0 0.4470 0.7410],'LineWidth',3);
ylabel('$J(\widetilde{p}_\mathbf{u})$','Interpreter','latex', ...
    'FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Cost function evolution');
box on;
end
