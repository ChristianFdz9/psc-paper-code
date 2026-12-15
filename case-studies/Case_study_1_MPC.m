function solution = Case_study_1_MPC()
% CASE_STUDY_1_PSC
% MPC controller for Case Study 1 with one inducer.
% PX0_CS1.mat must be in the same folder as this file.

%% Settings
MAKE_PLOTS = true;
USE_GPU_FORWARD_IF_AVAILABLE = true;

N_SIM = 800;
W = 10;
MPC_NC = 1;

NCG_MAX_ITER = 20;
NCG_MAX_LINESEARCH = 12;
NCG_GRAD_TOL = 1e-4;
NCG_COST_REL_TOL = 1e-7;
NCG_ARMIJO = 1e-4;
NCG_INITIAL_STEP = 1.0;
NCG_MAX_DECISION_STEP = 1.0;
NCG_BETA_MAX = 10.0;

PDF_MASS_TOL = 1e-6;
PDF_NEGATIVE_TOL = 1e-10;

if any([N_SIM,W,MPC_NC]<1) || any([N_SIM,W,MPC_NC]~=floor([N_SIM,W,MPC_NC]))
    error('N_SIM, W and MPC_NC must be positive integers.');
end

%% Model and discretization
nGene = 2;
Prot_mesh = [0 300 300; 0 300 300];
deltaT = 0.005;
R_constants = [11 100 8.40 1.0; 9 80 8.40 1.0];

dato.n_gene = nGene;
dato.R_constants = R_constants;

x1 = linspace(Prot_mesh(1,1),Prot_mesh(1,2),Prot_mesh(1,3)+1);
x2 = linspace(Prot_mesh(2,1),Prot_mesh(2,2),Prot_mesh(2,3)+1);

%% Initial distribution
scriptDir = fileparts(mfilename('fullpath'));
initialFile = fullfile(scriptDir,'PX0_CS1.mat');
if exist(initialFile,'file')~=2
    error('PX0_CS1.mat must be in the same folder as Case_study_1_MPC.m.');
end
[PX_initial,T0] = localLoadInitialPDF(initialFile);

expectedSize = [numel(x1),numel(x2)];
if ~isequal(size(PX_initial),expectedSize)
    error('PX0_CS1 has size %s; expected %d-by-%d.', ...
        mat2str(size(PX_initial)),expectedSize(1),expectedSize(2));
end
if any(~isfinite(PX_initial(:))) || any(PX_initial(:)<0)
    error('PX0_CS1 contains non-finite or negative values.');
end

%% Kappa limits
theta_c = 30;
h_c = 4;
theta_i = 0.1;
h_i = 2;
eps_kappa = 0.01;
max_x = x2(end);
kappa = localKappaFunction(theta_c,h_c,theta_i,h_i,max_x,eps_kappa);
if ~isfinite(kappa) || kappa<=0
    error('Invalid IPTG saturation limit.');
end

%% PIDE time step
 deltaTPIDE = deltaT;
if ~isfinite(deltaTPIDE) || deltaTPIDE<=0
    error('Invalid PIDE integration step.');
end
Ts = W*deltaTPIDE;

%% Common regional objective
if numel(x1)<160 || numel(x2)<130
    error('The original CS1 cost requires a distribution of at least 160-by-130.');
end
costWeights = localBuildCostWeights(expectedSize);

%% Build model operators and initialize the forward solver
controlTimer = tic;
model = localBuildCS1Model(dato,x1,x2,deltaTPIDE,kappa,costWeights, ...
    USE_GPU_FORWARD_IF_AVAILABLE);

massWeighCS1 = localTrapWeights(x1);
massWeights2 = localTrapWeights(x2);
initialMass = sum(sum((massWeighCS1*massWeights2.').*PX_initial));
if ~isfinite(initialMass) || initialMass<=0
    error('PX0_CS1 has non-positive or non-finite probability mass.');
end
PX_initial = PX_initial/initialMass;
P0 = localInitialBackend(PX_initial,model);

%% MPC optimizer settings
% The scalar decision v in [0,1] maps to I=kappa*sqrt(v).
vWarm = 0.25*ones(MPC_NC,1);
settings.maxIterations = NCG_MAX_ITER;
settings.maxLineSearch = NCG_MAX_LINESEARCH;
settings.gradientTolerance = NCG_GRAD_TOL;
settings.costRelativeTolerance = NCG_COST_REL_TOL;
settings.armijo = NCG_ARMIJO;
settings.initialStep = NCG_INITIAL_STEP;
settings.maxDecisionStep = NCG_MAX_DECISION_STEP;
settings.betaMax = NCG_BETA_MAX;

I_applied = nan(N_SIM,1);
costFunction = nan(N_SIM+1,1);
costFunction(1) = localCS1Cost(P0,model.costWeights);
completedIntervals = 0;
failureReason = '';

fprintf('Starting Case Study 1 MPC: %d intervals, dt=%.4g, Ts=%.4g (%s forward).\n', ...
    N_SIM,deltaTPIDE,Ts,ternary(model.useGPU,'GPU','CPU'));

%% Closed-loop receding-horizon MPC
for k = 1:N_SIM
    try
        [vOpt,Jopt,cache] = localSolveNCG( ...
            vWarm,P0,model,W,MPC_NC,settings);
    catch ME
        fprintf(2,'MPC optimizer failed at interval %d: %s\n',k,ME.message);
        vOpt = vWarm;
        Jopt = NaN;
        cache = [];
    end

    candidateBoundsOK = all(isfinite(vOpt)) && ...
        all(vOpt>=-1e-10) && all(vOpt<=1+1e-10);
    candidatePDFOK = false;
    if candidateBoundsOK && ~isempty(cache) && isfield(cache,'PDF')
        candidatePDFOK = localValidatePDFTrajectory( ...
            cache.PDF,model,PDF_MASS_TOL,PDF_NEGATIVE_TOL);
    end

    if ~candidateBoundsOK || ~candidatePDFOK || ~isfinite(Jopt)
        try
            [Jwarm,~,cacheWarm] = localCS1OCPValueGradient( ...
                vWarm,P0,model,W,MPC_NC);
            [warmPDFOK,warmMassError,warmMinimum] = ...
                localValidatePDFTrajectory(cacheWarm.PDF,model, ...
                PDF_MASS_TOL,PDF_NEGATIVE_TOL);
            if warmPDFOK && isfinite(Jwarm)
                vOpt = vWarm;
                Jopt = Jwarm;
                cache = cacheWarm;
            else
                failureReason = sprintf(['MPC iterate and shifted warm start are invalid ', ...
                    '(warm mass error %.3e, minimum PDF %.3e).'], ...
                    warmMassError,warmMinimum);
                fprintf('\nSTOP: %s\n',failureReason);
                break;
            end
        catch MEwarm
            failureReason = sprintf('MPC and fallback propagation failed at interval %d: %s', ...
                k,MEwarm.message);
            fprintf('\nSTOP: %s\n',failureReason);
            break;
        end
    end

    %% Apply the first optimized input block
    Vopt = reshape(vOpt(:),1,MPC_NC);
    IPTG = model.kappa*Vopt(1)^(1/model.muI);
    Inow = IPTG;
    if ~isfinite(IPTG) || IPTG< -1e-10 || IPTG>model.kappa*(1+1e-10)
        failureReason = sprintf('Applied input bound violated at interval %d.',k);
        fprintf('\nSTOP: %s\n',failureReason);
        break;
    end

    P0 = localEnsureBackend(cache.PDF{W+1},model);
    I_applied(k,:) = Inow;
    costFunction(k+1) = localCS1Cost(P0,model.costWeights);
    completedIntervals = k;

    if MPC_NC>1
        Vshift = [Vopt(2:end),Vopt(end)];
        vWarm = Vshift(:);
    else
        vWarm = vOpt;
    end
end

if model.useGPU
    try
        wait(gpuDevice);
    catch
    end
end

elapsedTime = toc(controlTimer);

%% Final values
n = completedIntervals;
I_applied = I_applied(1:n,:);
costFunction = costFunction(1:n+1);
finalPDF = double(localGather(P0));
finalCost = costFunction(end);
finalTime = n*Ts;

fprintf('Elapsed control time: %.3f seconds\n',elapsedTime);
fprintf('Final cost function value: %.10g\n',finalCost);
if ~isempty(failureReason)
    fprintf('Termination: %s\n',failureReason);
end

%% Plots
if MAKE_PLOTS
    if n>0
        localPlotInducers(I_applied,Ts);
        localPlotCost(costFunction,Ts);
    end
    figure('WindowStyle','docked');
    mesh(model.X1,model.X2,finalPDF);
    xlabel('Protein 1');
    ylabel('Protein 2');
    zlabel('Probability');
    title('Final joint probability distribution');
    box on;
end

%% Return results
solution.T = [localInitialTime(T0);localInitialTime(T0)+finalTime];
solution.x = {x1,x2};
solution.Xgrid = {model.X1,model.X2};
solution.PTX = finalPDF;
solution.Inducer = I_applied;
solution.CostFunction = costFunction;
solution.ElapsedTime = elapsedTime;
solution.CompletedIntervals = n;

%% Save complete results
resultsFile = fullfile(scriptDir,'Case_study_1_MPC_results.mat');
save(resultsFile,'solution','-v7.3');

fprintf('Results saved to: %s\n',resultsFile);
end


function [PX0,T0] = localLoadInitialPDF(fileName)
% Use PTX{11} when the file contains the original CS1 solution cell array,
% matching the source controller's explicit PX_sol{11} selection.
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

if exist('PX0','var')~=1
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


function t0 = localInitialTime(T0)
if isempty(T0)
    t0 = 0;
else
    t0 = double(T0(end));
end
end


function model = localBuildCS1Model(dato,x1,x2,dt,kappa,costWeights,useGPU)
model = struct();
model.dt = dt;
model.n1 = numel(x1);
model.n2 = numel(x2);
model.useGPU = false;
model.kappa = double(kappa);
model.muI = 2;
model.thetaI = 0.1;

model.K12 = 30; 
model.K21 = 32; 
model.H = 4;
model.eps1 = 0.1;
model.eps2 = 0.1;

model.km1 = double(dato.R_constants(1,1));
model.km2 = double(dato.R_constants(2,1));
model.b1 = double(dato.R_constants(1,2))/double(dato.R_constants(1,3));
model.b2 = double(dato.R_constants(2,2))/double(dato.R_constants(2,3));
model.gamma1 = double(dato.R_constants(1,4));
model.gamma2 = double(dato.R_constants(2,4));
if any([model.km1,model.km2,model.b1,model.b2,model.gamma1,model.gamma2]<=0)
    error('Invalid kinetic constants in R_constants.');
end

model.x1 = double(x1(:).');
model.x2 = double(x2(:).');
dx1 = diff(model.x1);
dx2 = diff(model.x2);
if any(dx1<=0) || any(dx2<=0) || ...
        max(abs(dx1-dx1(1)))>1e-10*max(1,abs(dx1(1))) || ...
        max(abs(dx2-dx2(1)))>1e-10*max(1,abs(dx2(1)))
    error('The CS1 solver requires strictly increasing uniform protein meshes.');
end

[model.X1,model.X2] = ndgrid(model.x1,model.x2);
model.Xbar1 = model.X1*exp(dt*model.gamma1);
model.Xbar2 = model.X2*exp(dt*model.gamma2);

model.expX1 = exp(model.X1/model.b1);
model.expMinusX1 = exp(-model.X1/model.b1);
model.expX2 = exp(model.X2/model.b2);
model.expMinusX2 = exp(-model.X2/model.b2);
model.expX1(isinf(model.expX1)) = realmax;
model.expMinusX1(isinf(model.expMinusX1)) = realmax;
model.expX2(isinf(model.expX2)) = realmax;
model.expMinusX2(isinf(model.expMinusX2)) = realmax;

model.C1 = localCumtrapzMatrix(model.x1);
model.C2 = localCumtrapzMatrix(model.x2);
model.Winterp = localBuildBilinearInterpolationMatrix( ...
    model.x1,model.x2,model.Xbar1,model.Xbar2);

w1 = localTrapWeights(model.x1);
w2 = localTrapWeights(model.x2);
model.massWeightsMatrix = w1*w2.';
model.massWeights = model.massWeightsMatrix(:);
model.mask = ones(model.n1,model.n2);
model.mask(end,:) = 0;
model.mask(:,end) = 0;
model.costWeights = costWeights;

if useGPU
    try
        model.x1g = gpuArray(model.x1);
        model.x2g = gpuArray(model.x2);
        model.X1g = gpuArray(model.X1);
        model.X2g = gpuArray(model.X2);
        model.Xbar1g = gpuArray(model.Xbar1);
        model.Xbar2g = gpuArray(model.Xbar2);
        model.expX1g = gpuArray(model.expX1);
        model.expMinusX1g = gpuArray(model.expMinusX1);
        model.expX2g = gpuArray(model.expX2);
        model.expMinusX2g = gpuArray(model.expMinusX2);
        model.useGPU = true;
    catch ME
        warning(['CS1 GPU setup failed: ', ME.message, ...
         '. Falling back to CPU.']);
        gpuFields = {'x1g','x2g','X1g','X2g','Xbar1g','Xbar2g', ...
            'expX1g','expMinusX1g','expX2g','expMinusX2g'};
        model = rmfield(model,intersect(fieldnames(model),gpuFields));
        model.useGPU = false;
    end
end
end


function C = localCumtrapzMatrix(x)
x = x(:);
n = numel(x);
Cfull = zeros(n,n);
for i = 2:n
    dx = diff(x(1:i));
    Cfull(i,1) = dx(1)/2;
    Cfull(i,i) = dx(end)/2;
    for j = 2:i-1
        Cfull(i,j) = (dx(j-1)+dx(j))/2;
    end
end
C = sparse(Cfull);
end


function Wmat = localBuildBilinearInterpolationMatrix(x1,x2,Xq1,Xq2)
x1 = x1(:);
x2 = x2(:);
n1 = numel(x1);
n2 = numel(x2);
N = n1*n2;
q1 = Xq1(:);
q2 = Xq2(:);
valid = q1>=x1(1) & q1<=x1(end) & q2>=x2(1) & q2<=x2(end);
rows = find(valid);
if isempty(rows)
    Wmat = sparse(N,N);
    return;
end
u1 = q1(valid);
u2 = q2(valid);
i1 = floor((u1-x1(1))/(x1(2)-x1(1)))+1;
i2 = floor((u2-x2(1))/(x2(2)-x2(1)))+1;
i1 = min(max(i1,1),n1-1);
i2 = min(max(i2,1),n2-1);
a1 = (u1-x1(i1))./(x1(i1+1)-x1(i1));
a2 = (u2-x2(i2))./(x2(i2+1)-x2(i2));
a1 = min(max(a1,0),1);
a2 = min(max(a2,0),1);
c11 = i1+(i2-1)*n1;
c21 = (i1+1)+(i2-1)*n1;
c12 = i1+i2*n1;
c22 = (i1+1)+i2*n1;
rr = [rows;rows;rows;rows];
cc = [c11;c21;c12;c22];
vv = [(1-a1).*(1-a2);a1.*(1-a2);(1-a1).*a2;a1.*a2];
Wmat = sparse(rr,cc,vv,N,N);
end


function w = localTrapWeights(x)
x = x(:);
n = numel(x);
dx = diff(x);
w = zeros(n,1);
w(1) = dx(1)/2;
w(end) = dx(end)/2;
if n>2
    w(2:end-1) = (dx(1:end-1)+dx(2:end))/2;
end
end


function [c1,c2,dc2dv] = localCS1Regulation(v,model,forceCPU)
if nargin<3
    forceCPU = false;
end
v = min(max(double(v),0),1);
if model.useGPU && ~forceCPU
    X1 = model.X1g;
    X2 = model.X2g;
else
    X1 = model.X1;
    X2 = model.X2;
end

% The unactuated promoter remains under its basal regulation.
KH12 = model.K12^model.H;
X2H = X2.^model.H;
rho12 = KH12./(KH12+X2H);
c1 = rho12+model.eps1*(1-rho12);

scale = (model.kappa/model.thetaI)^model.muI;
f2 = 1/(1+scale*v);
df2dv = -scale/(1+scale*v)^2;

KH21 = model.K21^model.H;
X1H = X1.^model.H;
den21 = KH21+X1H.*f2;
rho21 = KH21./den21;
c2 = rho21+model.eps2*(1-rho21);
if nargout>2
    drhodv = -(KH21.*X1H)./(den21.^2).*df2dv;
    dc2dv = (1-model.eps2).*drhodv;
end
end


function [pNew,cache] = localCS1ForwardStep(pOld,v,model,storeCache)
if nargin<4
    storeCache = false;
end

if model.useGPU
    [c1,c2] = localCS1Regulation(v,model,false);
    if isa(pOld,'gpuArray')
        P = pOld;
    else
        P = gpuArray(pOld);
    end
    pBar = interpn(model.x1g,model.x2g,P,model.Xbar1g,model.Xbar2g);
    pBar(~isfinite(pBar)) = 0;
    Lix1 = model.km1/model.b1.*model.expMinusX1g.* ...
        cumtrapz(model.x1g,model.expX1g.*c1.*P,1);
    Lix2 = model.km2/model.b2.*model.expMinusX2g.* ...
        cumtrapz(model.x2g,model.expX2g.*c2.*P,2);
    denominator = 1+model.dt*(model.km1*c1+model.km2*c2- ...
        model.gamma1-model.gamma2);
    pRaw = (pBar+model.dt*(Lix1+Lix2))./denominator;
    pRaw(~isfinite(pRaw)) = 0;
    pRaw(end,:) = 0;
    pRaw(:,end) = 0;
    mass = double(gather(trapz(model.x2g,trapz(model.x1g,pRaw,1),2)));
    if ~isfinite(mass) || mass<=0
        error('CS1 PIDE produced non-positive or non-finite PDF mass.');
    end
    pNew = pRaw/mass;
    if storeCache
        cache.pRaw = double(gather(pRaw));
        cache.denominator = double(gather(denominator));
        cache.mass = mass;
    else
        cache = [];
    end
else
    P = double(localGather(pOld));
    pBar = reshape(model.Winterp*P(:),model.n1,model.n2);
    [c1,c2] = localCS1Regulation(v,model,true);
    Lix1 = model.km1/model.b1.*model.expMinusX1.* ...
        (model.C1*(model.expX1.*c1.*P));
    Lix2 = model.km2/model.b2.*model.expMinusX2.* ...
        ((model.expX2.*c2.*P)*model.C2.');
    denominator = 1+model.dt*(model.km1*c1+model.km2*c2- ...
        model.gamma1-model.gamma2);
    numerator = pBar+model.dt*(Lix1+Lix2);
    pRaw = numerator./denominator;
    pRaw(~isfinite(pRaw)) = 0;
    pRaw(end,:) = 0;
    pRaw(:,end) = 0;
    mass = model.massWeights.'*pRaw(:);
    if ~isfinite(mass) || mass<=0
        error('CS1 PIDE produced non-positive or non-finite PDF mass.');
    end
    pNew = pRaw/mass;
    if storeCache
        cache.pRaw = pRaw;
        cache.denominator = denominator;
        cache.mass = mass;
    else
        cache = [];
    end
end
end


function [score,dScore] = localCS1CostGradient(P,costWeights)
P = double(localGather(P));
if isempty(P) || any(~isfinite(P(:)))
    error('CS1 cost received an empty or non-finite PDF.');
end
maxValue = max(P(:));
if ~isfinite(maxValue) || maxValue<=0
    error('CS1 cost received a non-positive PDF maximum.');
end
weightedSum = sum(costWeights(:).*P(:));
score = weightedSum/maxValue;

if nargout<2
    return;
end

% Exact derivative when the PDF maximum is unique; at numerical ties use
% the symmetric subgradient over all active maximum entries.
tol = max(1e-13*abs(maxValue),10*eps(maxValue));
active = abs(P-maxValue)<=tol;
nActive = max(1,nnz(active));
dMax = double(active)/nActive;
dScore = costWeights/maxValue-(weightedSum/(maxValue^2))*dMax;
end


function score = localCS1Cost(P,costWeights)
score = localCS1CostGradient(P,costWeights);
end


function [J,g,cache] = localCS1OCPValueGradient(v,P0,model,W,Nc)
v = min(max(double(v(:)),0),1);
V = reshape(v,1,Nc);
nSteps = Nc*W;
PDF = cell(nSteps+1,1);
stepCache = cell(nSteps,1);
PDF{1} = localInitialBackend(P0,model);

for q = 1:nSteps
    block = ceil(q/W);
    [PDF{q+1},stepCache{q}] = localCS1ForwardStep( ...
        PDF{q},V(block),model,true);
end

[Pterminal,dScore] = localCS1CostGradient(PDF{end},model.costWeights);
J = -Pterminal;
lambda = -dScore;
g = zeros(Nc,1);

for q = nSteps:-1:1
    block = ceil(q/W);
    Pprevious = double(localGather(PDF{q}));
    [lambdaPrevious,gradValue] = localCS1ReverseStep( ...
        lambda,Pprevious,stepCache{q},model,V(block));
    g(block) = g(block)+gradValue;
    lambda = lambdaPrevious;
end

cache.PDF = PDF;
cache.steps = stepCache;
cache.decision = v;
cache.controlBlocks = V(:);
cache.physicalInducer = model.kappa.*V(:).^(1/model.muI);
end


function J = localCS1OCPCostOnly(v,P0,model,W,Nc)
v = min(max(double(v(:)),0),1);
V = reshape(v,1,Nc);
P = localInitialBackend(P0,model);
for q = 1:Nc*W
    block = ceil(q/W);
    [P,~] = localCS1ForwardStep(P,V(block),model,false);
end
J = -localCS1Cost(P,model.costWeights);
end


function [lambdaPrevious,gradValue] = localCS1ReverseStep(lambdaNext, ...
    Pprevious,step,model,v)
raw = step.pRaw;
denominator = step.denominator;
mass = step.mass;
normalizationScalar = sum(lambdaNext(:).*raw(:))/(mass^2);
lambdaRaw = lambdaNext/mass-model.massWeightsMatrix*normalizationScalar;

lambdaNumerator = (lambdaRaw.*model.mask)./denominator;
[c1,c2,dc2dv] = localCS1Regulation(v,model,true); %#ok<ASGLU>

interpTranspose = reshape(model.Winterp.'*lambdaNumerator(:),model.n1,model.n2);
L1Transpose = model.km1/model.b1.*model.expX1.*c1.* ...
    (model.C1.'*(model.expMinusX1.*lambdaNumerator));
L2Transpose = model.km2/model.b2.*model.expX2.*c2.* ...
    ((model.expMinusX2.*lambdaNumerator)*model.C2);
lambdaPrevious = interpTranspose+model.dt*(L1Transpose+L2Transpose);

numerator = raw.*denominator;
L2v = model.km2/model.b2.*model.expMinusX2.* ...
    ((model.expX2.*dc2dv.*Pprevious)*model.C2.');
dNumerator = model.dt*L2v;
dDenominator = model.dt*model.km2*dc2dv;
dRaw = model.mask.*(dNumerator./denominator- ...
    numerator.*dDenominator./(denominator.^2));
gradValue = sum(lambdaRaw(:).*dRaw(:));
end


function P = localInitialBackend(P0,model)
if model.useGPU
    if isa(P0,'gpuArray')
        P = P0;
    else
        P = gpuArray(P0);
    end
else
    P = double(localGather(P0));
end
end


function [v,J,cache] = localSolveNCG(v0,P0,model,W,Nc,settings)
v = min(max(double(v0(:)),0),1);
[J,g,cache] = localCS1OCPValueGradient(v,P0,model,W,Nc);
direction = -g;

for iter = 1:settings.maxIterations
    kkt = localProjectedKKTResidual(v,g);
    if kkt<=settings.gradientTolerance
        break;
    end

    feasibleDirection = min(max(v+direction,0),1)-v;
    descentThreshold = 1e-12*max(1,norm(g)*norm(feasibleDirection));
    if g.'*feasibleDirection>=-descentThreshold
        direction = -g;
        feasibleDirection = min(max(v+direction,0),1)-v;
    end
    if norm(feasibleDirection,inf)<=1e-14
        break;
    end

    [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
        localCS1ArmijoSearch(v,J,g,direction,P0,model,W,Nc,settings);
    if ~accepted
        direction = -g;
        [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
            localCS1ArmijoSearch(v,J,g,direction,P0,model,W,Nc,settings);
    end
    if ~accepted
        break;
    end

    [JNew,gNew,cacheNew] = localCS1OCPValueGradient( ...
        vNew,P0,model,W,Nc);
    y = gNew-g;
    if projectionChanged || mod(iter,numel(v))==0
        beta = 0;
    else
        dy = pathDirection.'*y;
        if dy>1e-14*max(1,norm(pathDirection)*norm(y))
            betaHZ = (y-2*pathDirection*(y.'*y/dy)).'*gNew/dy;
            if ~isfinite(betaHZ)
                betaHZ = 0;
            end
            beta = min(max(betaHZ,0),settings.betaMax);
        else
            beta = 0;
        end
    end
    directionNew = -gNew+beta*pathDirection;
    feasibleNext = min(max(vNew+directionNew,0),1)-vNew;
    if gNew.'*feasibleNext>=-1e-12*max(1,norm(gNew)*norm(feasibleNext))
        directionNew = -gNew;
    end

    relCostChange = abs(JNew-J)/max(1,abs(J));
    v = vNew;
    J = JNew;
    g = gNew;
    cache = cacheNew;
    direction = directionNew;

    if localProjectedKKTResidual(v,g)<=settings.gradientTolerance || ...
            relCostChange<=settings.costRelativeTolerance
        break;
    end
end
end


function [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
    localCS1ArmijoSearch(v,J,g,direction,P0,model,W,Nc,settings)
accepted = false;
vNew = v;
JNew = J;
pathDirection = min(max(v+direction,0),1)-v;
projectionChanged = norm(pathDirection-direction,inf)> ...
    1e-10*max(1,norm(direction,inf));
directionNorm = norm(pathDirection,inf);
if ~isfinite(directionNorm) || directionNorm<=eps
    return;
end

alpha = min(settings.initialStep,settings.maxDecisionStep/directionNorm);
for ls = 1:settings.maxLineSearch
    candidate = min(max(v+alpha*pathDirection,0),1);
    step = candidate-v;
    directionalDerivative = g.'*step;
    if norm(step,inf)>1e-14 && directionalDerivative<0
        try
            candidateCost = localCS1OCPCostOnly(candidate,P0,model,W,Nc);
        catch
            candidateCost = Inf;
        end
        if isfinite(candidateCost) && ...
                candidateCost<=J+settings.armijo*directionalDerivative
            accepted = true;
            vNew = candidate;
            JNew = candidateCost;
            return;
        end
    end
    alpha = alpha/2;
end
end


function residual = localProjectedKKTResidual(v,g)
violation = zeros(size(g));
tol = 1e-9;
for j = 1:numel(g)
    if v(j)<=tol
        violation(j) = max(0,-g(j));
    elseif v(j)>=1-tol
        violation(j) = max(0,g(j));
    else
        violation(j) = abs(g(j));
    end
end
residual = norm(violation,inf)/max(1,norm(g,inf));
end


function [valid,maxMassError,minPDFValue] = localValidatePDFTrajectory(PDF,model,massTol,negativeTol)
valid = true;
maxMassError = 0;
minPDFValue = Inf;
for q = 2:numel(PDF)
    P = double(localGather(PDF{q}));
    if isempty(P) || any(~isfinite(P(:)))
        valid = false;
        maxMassError = Inf;
        minPDFValue = -Inf;
        return;
    end
    minPDFValue = min(minPDFValue,min(P(:)));
    mass = model.massWeights.'*P(:);
    maxMassError = max(maxMassError,abs(mass-1));
    if ~isfinite(mass) || mass<=0 || abs(mass-1)>massTol || ...
            min(P(:))< -negativeTol
        valid = false;
        return;
    end
end
if isinf(minPDFValue)
    minPDFValue = NaN;
end
end


function P = localEnsureBackend(P,model)
if model.useGPU
    if ~isa(P,'gpuArray')
        P = gpuArray(P);
    end
else
    P = double(localGather(P));
end
end


function y = localGather(x)
if isa(x,'gpuArray')
    y = gather(x);
else
    y = x;
end
end


function out = ternary(condition,trueValue,falseValue)
if condition
    out = trueValue;
else
    out = falseValue;
end
end


function kappa = localKappaFunction(theta_c,h_c,theta_i,h_i,max_x,epsVal)
n = numel(theta_c);
if any([numel(h_c),numel(theta_i),numel(h_i), ...
        numel(max_x),numel(epsVal)]~=n)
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
    target = 1-epsVal(i);
    f = @(I) K^H./(K^H+Z^H./(1+(I./theta).^mu));
    fVals = f(Ivals);
    idx = find((fVals(1:end-1)-target).*(fVals(2:end)-target)<0,1,'first');
    if isempty(idx)
        error('Could not bracket the kappa solution for component %d.',i);
    end
    kappa(i) = fzero(@(I) f(I)-target,[Ivals(idx),Ivals(idx+1)]);
end
end


function weights = localBuildCostWeights(pdfSize)
weights = zeros(pdfSize);
weights(60:160,1:25) = weights(60:160,1:25)+1;
weights(1:25,50:130) = weights(1:25,50:130)+1;
weights(1:60,1:50) = weights(1:60,1:50)-2;
end


function localPlotInducers(I,Ts)
N = numel(I);
timeEdges = (0:N)'*Ts;
figure('WindowStyle','docked');
stairs(timeEdges,[I(:);I(end)],'LineWidth',2);
xlim([0,N*Ts]);
ylabel('$I$','Interpreter','latex','FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Inducer dynamic');
box on;
end


function localPlotCost(costFunction,Ts)
time = (0:numel(costFunction)-1)'*Ts;
figure('WindowStyle','docked');
plot(time,costFunction,'Color',[0 0.4470 0.7410],'LineWidth',3);
ylabel('$J(\widetilde{p}_\mathbf{u})$','Interpreter','latex', ...
    'FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Cost function evolution');
box on;
end
