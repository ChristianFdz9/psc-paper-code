function solution = Case_study_3_MPC()
% Three-gene stochastic oscillator: receding-horizon MPC.
% PX0_CS3.mat must be in the same folder.

%% Settings 
N_SIM = 3500;
W = 2;
MPC_NC = 1;
USE_GPU_FORWARD_IF_AVAILABLE = true;
MAKE_PLOTS = true;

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

deltaT = 0.005;
Prot_mesh = [0 1000 250; 0 1000 250; 0 1000 250];
R_constants = [125 90 17.682200 1.0; ...
               100 110 17.682200 1.0; ...
               115 100 17.682200 1.0];
targetPoint = [273 273 273];

if any([N_SIM,W,MPC_NC]<1) || any([N_SIM,W,MPC_NC]~=floor([N_SIM,W,MPC_NC]))
    error('N_SIM, W and MPC_NC must be positive integers.');
end

%% Initial distribution
scriptFolder = fileparts(mfilename('fullpath'));
initialFile = fullfile(scriptFolder,'PX0_CS3.mat');
if exist(initialFile,'file')~=2
    error('PX0_CS3.mat must be in the same folder as Case_study_3_MPC.m.');
end
[PX_initial,T0] = load_initial_distribution(initialFile);

%% Model and discretization
theta_c = [200 200 200];
h_c = [8 9 7];
theta_i = [0.08 0.06 0.11];
h_i = [2 2 2];
eps_kappa = [0.01 0.01 0.01];
max_x = Prot_mesh(:,2).';
kappa = kappa_function(theta_c,h_c,theta_i,h_i,max_x,eps_kappa);
muI = h_i;

useGPU = false;
if USE_GPU_FORWARD_IF_AVAILABLE
    useGPU = localGPUAvailable(2.0e9);
end
model = build_pide_model(Prot_mesh,deltaT,R_constants,kappa, ...
                         theta_i,muI,useGPU);
expectedSize = [model.n1 model.n2 model.n3];
if ~isequal(size(PX_initial),expectedSize)
    error('PX0_CS3.mat has size %s; expected %s.', ...
        mat2str(size(PX_initial)),mat2str(expectedSize));
end
if any(~isfinite(PX_initial(:))) || any(PX_initial(:)<0)
    error('The initial distribution must be finite and nonnegative.');
end
initialMass = localMass(PX_initial,model.x);
if ~isfinite(initialMass) || initialMass<=0
    error('PX0_CS3.mat has non-positive or non-finite probability mass.');
end
PX_initial = PX_initial/initialMass;
P0 = localInitialBackend(PX_initial,model);

[~,targetIdx(1)] = min(abs(model.x{1}-targetPoint(1)));
[~,targetIdx(2)] = min(abs(model.x{2}-targetPoint(2)));
[~,targetIdx(3)] = min(abs(model.x{3}-targetPoint(3)));

%% MPC optimizer settings
vWarm = 0.25*ones(3*MPC_NC,1);
settings.maxIterations = NCG_MAX_ITER;
settings.maxLineSearch = NCG_MAX_LINESEARCH;
settings.gradientTolerance = NCG_GRAD_TOL;
settings.costRelativeTolerance = NCG_COST_REL_TOL;
settings.armijo = NCG_ARMIJO;
settings.initialStep = NCG_INITIAL_STEP;
settings.maxDecisionStep = NCG_MAX_DECISION_STEP;
settings.betaMax = NCG_BETA_MAX;

I_applied = nan(N_SIM,3);
costFunction = nan(N_SIM+1,1);
costFunction(1) = localTargetScore(P0,targetIdx);
completedIntervals = 0;
failureReason = '';
Ts = W*deltaT;
fprintf('Starting CS3 MPC: %d intervals, dt=%.4g, Ts=%.4g (%s forward).\n', ...
    N_SIM,deltaT,Ts,ternary(model.useGPU,'GPU','CPU'));

%% Target achievement monitoring
reached = false;
k_target = NaN;
time_cpu_target = NaN;
time_wall_target = NaN;

reached_stable = false;
k_stable = NaN;
time_cpu_stable = NaN;
time_wall_stable = NaN;

%% Closed-loop receding-horizon MPC
controlCpuTimer = cputime;
controlTimer = tic;
for k = 1:N_SIM
    try
        [vOpt,Jopt,cache] = localSolveNCG( ...
            vWarm,P0,model,W,MPC_NC,targetIdx,settings);
    catch ME
        vOpt = vWarm;
        Jopt = NaN;
        cache = [];
        fprintf(2,'MPC optimizer failed at interval %d: %s\n',k,ME.message);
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
            [Jwarm,~,cacheWarm] = localOCPValueGradient( ...
                vWarm,P0,model,W,MPC_NC,targetIdx);
            [warmPDFOK,~,~] = localValidatePDFTrajectory( ...
                cacheWarm.PDF,model,PDF_MASS_TOL,PDF_NEGATIVE_TOL);
            if warmPDFOK && isfinite(Jwarm)
                vOpt = vWarm;
                Jopt = Jwarm;
                cache = cacheWarm;
            else
                failureReason = sprintf('MPC iterate and warm start are invalid at interval %d.',k);
                clear cache cacheWarm
                break;
            end
        catch MEwarm
            failureReason = sprintf('MPC and warm-start propagation failed at interval %d: %s', ...
                k,MEwarm.message);
            clear cache
            break;
        end
    end

    Vopt = reshape(vOpt,3,MPC_NC).';
    Uopt = model.kappa.*Vopt.^(1./model.muI);
    Inow = Uopt(1,:);
    if any(~isfinite(Inow)) || any(Inow< -1e-10) || ...
            any(Inow>model.kappa.*(1+1e-10))
        failureReason = sprintf('Input constraints violated at interval %d.',k);
        clear cache
        break;
    end

    P0 = cache.PDF{W+1};
    I_applied(k,:) = Inow;
    costFunction(k+1) = localTargetScore(P0,targetIdx);
    completedIntervals = k;

    cost = costFunction(k+1);

    if ~reached && cost >= 0.999999
        reached = true;
        k_target = k;
        time_cpu_target = cputime - controlCpuTimer;
        time_wall_target = toc(controlTimer);
    
        fprintf('Target reached: k=%d, CPU=%.3f s, Elapsed Time=%.3f s\n', ...
            k_target,time_cpu_target,time_wall_target);
    end
    
    if ~reached_stable && k >= 700 && cost >= 0.999999
        reached_stable = true;
        k_stable = k;
        time_cpu_stable = cputime - controlCpuTimer;
        time_wall_stable = toc(controlTimer);
    
        fprintf('Stable target reached: k=%d, CPU=%.3f s, Elapsed Time=%.3f s\n', ...
            k_stable,time_cpu_stable,time_wall_stable);
    end

    if MPC_NC>1
        Vshift = [Vopt(2:end,:);Vopt(end,:)];
        vWarm = reshape(Vshift.',[],1);
    else
        vWarm = vOpt;
    end
    clear cache cacheWarm
end

if model.useGPU
    wait(gpuDevice);
end

elapsedControlTime = toc(controlTimer);
elapsedCPUTime = cputime - controlCpuTimer;
n = completedIntervals;
I_applied = I_applied(1:n,:);
costFunction = costFunction(1:n+1);
finalPDF = double(localGather(P0));
finalScore = localTargetScore(finalPDF,targetIdx);
fprintf('Elapsed control time: %.3f seconds\n',elapsedControlTime);
fprintf('Final cost function value: %.10g\n',finalScore);
if ~isempty(failureReason)
    fprintf('Termination: %s\n',failureReason);
end

%% Plots
if MAKE_PLOTS

    if n > 0
        plot_inducer_dynamics(I_applied,n,W,deltaT);
        plot_cost_function(costFunction,W,deltaT);
    end

    figure('WindowStyle','docked','Color','w');

    PXmax = max(finalPDF(:));
    alpha_min = 0.1;
    alpha_max = 0.99;
    nlevels = 9;

    levels = linspace(alpha_min*PXmax,alpha_max*PXmax,nlevels);
    cmap = parula(nlevels);
    face_alpha = linspace(alpha_min,alpha_max,nlevels);

    hold on;

    for i = 1:nlevels

        [faces,vertices] = isosurface(finalPDF,levels(i));

        if isempty(faces)
            continue;
        end

        % Convert index coordinates to physical protein coordinates.
        idx1 = vertices(:,2);
        idx2 = vertices(:,1);
        idx3 = vertices(:,3);

        vertices(:,1) = interp1(1:numel(model.x{1}),model.x{1},idx1);
        vertices(:,2) = interp1(1:numel(model.x{2}),model.x{2},idx2);
        vertices(:,3) = interp1(1:numel(model.x{3}),model.x{3},idx3);

        p = patch('Faces',faces,'Vertices',vertices);
        p.FaceColor = cmap(i,:);
        p.EdgeColor = 'none';
        p.FaceAlpha = face_alpha(i);
    end

    camlight headlight;
    lighting gouraud;
    axis tight;
    axis equal;
    grid on;
    view(3);
    set(gca,'FontSize',16);

    xlabel('Protein 1');
    ylabel('Protein 2');
    zlabel('Protein 3');
    title(sprintf('Final Controlled Distribution at $t = %.3f$', ...
        n*W*deltaT),'Interpreter','latex');

    box on;
    hold off;
end

%% Results
if isempty(T0)
    initialTime = 0;
else
    initialTime = T0(end);
end
solution.T = [initialTime; initialTime+n*Ts];
solution.x = model.x;
solution.PTX = finalPDF;
solution.Inducers = I_applied;
solution.CostFunction = costFunction;
solution.ElapsedTime = elapsedControlTime;
solution.ElapsedCPUTime = elapsedCPUTime;
solution.TargetReached = reached;
solution.k_target = k_target;
solution.time_cpu_target = time_cpu_target;
solution.time_wall_target = time_wall_target;
solution.StableTargetReached = reached_stable;
solution.k_stable = k_stable;
solution.time_cpu_stable = time_cpu_stable;
solution.time_wall_stable = time_wall_stable;
solution.FinalScore = finalScore;
solution.CompletedIntervals = n;
solution.TargetPoint = targetPoint;
solution.TargetIndex = targetIdx;
solution.TargetGridPoint = [model.x{1}(targetIdx(1)), ...
    model.x{2}(targetIdx(2)),model.x{3}(targetIdx(3))];
solution.Kappa = kappa;
solution.FailureReason = failureReason;
end

%% Local functions
function [P,T] = load_initial_distribution(fileName)
S = load(fileName);
T = [];
if isfield(S,'PX0')
    P = S.PX0;
elseif isfield(S,'PX')
    P = S.PX;
elseif isfield(S,'solution') && isstruct(S.solution) && isfield(S.solution,'PTX')
    P0 = S.solution.PTX;
    if iscell(P0)
        P = P0{end};
    else
        P = P0;
    end
    if isfield(S.solution,'T')
        T = S.solution.T;
    end
else
    error('PX0_CS3.mat must contain PX0, PX, or solution.PTX{11}.');
end
P = double(localGather(P));
clear P0;
clear S;
end

function model = build_pide_model(mesh,dt,R,kappa,thetaI,muI,useGPU)
model = struct();
model.dt = dt;
model.R = R;
model.kappa = kappa(:).';
model.thetaI = thetaI(:).';
model.muI = muI(:).';
model.nuI = muI(:).';
model.K = [200 200 200];
model.H = [8 9 7];
model.eps1 = 0.15;
model.eps2 = 1.0;
model.km = R(:,1).';
model.b = (R(:,2)./R(:,3)).';
model.gamma = R(:,4).';
model.x = cell(3,1);
model.n = zeros(1,3);
model.eX = cell(3,1);
model.eMinusX = cell(3,1);
model.lo = cell(3,1);
model.w0 = cell(3,1);
model.w1 = cell(3,1);
model.Winterp = cell(3,1);
model.wQuad = cell(3,1);
model.useGPU = useGPU;

for d = 1:3
    model.n(d) = mesh(d,3)+1;
    model.x{d} = linspace(mesh(d,1),mesh(d,2),model.n(d));
    model.eX{d} = exp(model.x{d}/model.b(d));
    model.eMinusX{d} = exp(-model.x{d}/model.b(d));
    model.wQuad{d} = localTrapWeights(model.x{d});
    q = model.x{d}*exp(dt*model.gamma(d));
    valid = q>=model.x{d}(1) & q<=model.x{d}(end);
    lo = floor((q-model.x{d}(1))/(model.x{d}(2)-model.x{d}(1)))+1;
    lo = min(max(lo,1),model.n(d)-1);
    a = (q-model.x{d}(lo))./(model.x{d}(lo+1)-model.x{d}(lo));
    a = min(max(a,0),1);
    w0 = 1-a; w1 = a;
    w0(~valid) = 0; w1(~valid) = 0;
    model.lo{d} = lo;
    model.w0{d} = w0;
    model.w1{d} = w1;
    rows = find(valid);
    loValid = lo(valid).';
    w0Valid = w0(valid).';
    w1Valid = w1(valid).';
    model.Winterp{d} = sparse([rows;rows], ...
        [loValid;loValid+1],[w0Valid;w1Valid], ...
        model.n(d),model.n(d));
end

if model.useGPU
    try
        for d = 1:3
            model.xg{d} = gpuArray(model.x{d});
            model.eXg{d} = gpuArray(model.eX{d});
            model.eMinusXg{d} = gpuArray(model.eMinusX{d});
            model.w0g{d} = gpuArray(model.w0{d});
            model.w1g{d} = gpuArray(model.w1{d});
        end
    catch
        model.useGPU = false;
        model = rmfield(model,intersect(fieldnames(model), ...
            {'xg','eXg','eMinusXg','w0g','w1g'}));
    end
end
model.n1 = model.n(1); model.n2 = model.n(2); model.n3 = model.n(3);
end

function control = localRegulationFromV(v,model)
v = min(max(double(v(:).'),0),1);
scale = (model.kappa./model.thetaI).^model.muI;
f = 1./(1+scale.*v);
dfdv = -scale./(1+scale.*v).^2;
Kpow = model.K.^model.H;

D1 = Kpow(1)+model.x{2}.^model.H(1)*f(1);
sig1 = Kpow(1)./D1;
dsig1 = -(Kpow(1)*model.x{2}.^model.H(1))./(D1.^2)*dfdv(1);
D2 = Kpow(2)+model.x{3}.^model.H(2)*f(2);
sig2 = Kpow(2)./D2;
dsig2 = -(Kpow(2)*model.x{3}.^model.H(2))./(D2.^2)*dfdv(2);
D3 = Kpow(3)+model.x{1}.^model.H(3)*f(3);
sig3 = Kpow(3)./D3;
dsig3 = -(Kpow(3)*model.x{1}.^model.H(3))./(D3.^2)*dfdv(3);

control.c1 = model.eps1*(1-sig1)+model.eps2*sig1;
control.c2 = model.eps1*(1-sig2)+model.eps2*sig2;
control.c3 = model.eps1*(1-sig3)+model.eps2*sig3;
control.dc1 = (model.eps2-model.eps1)*dsig1;
control.dc2 = (model.eps2-model.eps1)*dsig2;
control.dc3 = (model.eps2-model.eps1)*dsig3;
end

function [Pnew,cache] = localPIDEForwardStep(P,control,model,storeCache,forceCPU)
if nargin<5, forceCPU = false; end
useGPU = model.useGPU && ~forceCPU;
if useGPU
    if ~isa(P,'gpuArray'), P = gpuArray(P); end
    x = model.xg; eX = model.eXg; eMinusX = model.eMinusXg;
    w0 = model.w0g; w1 = model.w1g;
    c1 = reshape(gpuArray(control.c1),[1 model.n2 1]);
    c2 = reshape(gpuArray(control.c2),[1 1 model.n3]);
    c3 = reshape(gpuArray(control.c3),[model.n1 1 1]);
else
    P = double(localGather(P));
    x = model.x; eX = model.eX; eMinusX = model.eMinusX;
    w0 = model.w0; w1 = model.w1;
    c1 = reshape(control.c1,[1 model.n2 1]);
    c2 = reshape(control.c2,[1 1 model.n3]);
    c3 = reshape(control.c3,[model.n1 1 1]);
end

Pbar = P(model.lo{1},:,:).*reshape(w0{1},[model.n1 1 1]) + ...
       P(model.lo{1}+1,:,:).*reshape(w1{1},[model.n1 1 1]);
Pbar = Pbar(:,model.lo{2},:).*reshape(w0{2},[1 model.n2 1]) + ...
       Pbar(:,model.lo{2}+1,:).*reshape(w1{2},[1 model.n2 1]);
Pbar = Pbar(:,:,model.lo{3}).*reshape(w0{3},[1 1 model.n3]) + ...
       Pbar(:,:,model.lo{3}+1).*reshape(w1{3},[1 1 model.n3]);
Pbar(~isfinite(Pbar)) = 0;

E1 = reshape(eX{1},[model.n1 1 1]); M1 = reshape(eMinusX{1},[model.n1 1 1]);
E2 = reshape(eX{2},[1 model.n2 1]); M2 = reshape(eMinusX{2},[1 model.n2 1]);
E3 = reshape(eX{3},[1 1 model.n3]); M3 = reshape(eMinusX{3},[1 1 model.n3]);

term = cumtrapz(x{1},E1.*c1.*P,1);
Pbar = Pbar+model.dt*(model.km(1)/model.b(1))*M1.*term;
clear term
term = cumtrapz(x{2},E2.*c2.*P,2);
Pbar = Pbar+model.dt*(model.km(2)/model.b(2))*M2.*term;
clear term
term = cumtrapz(x{3},E3.*c3.*P,3);
Pbar = Pbar+model.dt*(model.km(3)/model.b(3))*M3.*term;
clear term

den = 1+model.dt*(model.km(1)*c1+model.km(2)*c2+ ...
    model.km(3)*c3-sum(model.gamma));
raw = Pbar./den;
raw(~isfinite(raw)) = 0;
raw(end,:,:) = 0; raw(:,end,:) = 0; raw(:,:,end) = 0;
clear Pbar
mass = double(localGather(localMass(raw,x)));
if ~isfinite(mass) || mass<=0
    error('The 3-D PIDE step produced a non-positive probability mass.');
end

if storeCache
    cache.pRaw = double(localGather(raw));
    cache.denominator = double(localGather(den));
    cache.mass = mass;
    Pnew = [];
else
    Pnew = raw/mass;
    cache = [];
end
end

function [J,g,cache] = localOCPValueGradient(v,P0,model,W,Nc,targetIdx)
v = min(max(double(v(:)),0),1);
V = reshape(v,3,Nc).';
nSteps = Nc*W;
PDF = cell(nSteps+1,1);
PDF{1} = localInitialBackend(P0,model);
for q = 1:nSteps
    block = ceil(q/W);
    control = localRegulationFromV(V(block,:),model);
    PDF{q+1} = localPIDEForwardStep(PDF{q},control,model,false,false);
end

Pterminal = double(localGather(PDF{end}));
[score,dScore] = localTargetScoreGradient(Pterminal,targetIdx);
J = -score;
lambda = -dScore;
clear Pterminal dScore
g = zeros(3*Nc,1);

% Recompute each forward-step cache during the reverse sweep to avoid
% retaining several additional 251-by-251-by-251 arrays in memory.
for q = nSteps:-1:1
    block = ceil(q/W);
    Pprevious = double(localGather(PDF{q}));
    control = localRegulationFromV(V(block,:),model);
    [~,stepCache] = localPIDEForwardStep( ...
        Pprevious,control,model,true,true);
    [lambdaPrevious,gradStep] = localPIDEReverseStep( ...
        lambda,Pprevious,stepCache,control,model);
    ix = 3*block-2:3*block;
    g(ix) = g(ix)+gradStep(:);
    lambda = lambdaPrevious;
    clear stepCache Pprevious lambdaPrevious
end
cache.PDF = PDF;
end

function J = localOCPCostOnly(v,P0,model,W,Nc,targetIdx)
v = min(max(double(v(:)),0),1);
V = reshape(v,3,Nc).';
P = localInitialBackend(P0,model);
for q = 1:Nc*W
    block = ceil(q/W);
    control = localRegulationFromV(V(block,:),model);
    P = localPIDEForwardStep(P,control,model,false,false);
end
J = -localTargetScore(P,targetIdx);
end

function [lambdaPrevious,gradV] = localPIDEReverseStep(lambdaNext,Pprevious, ...
    step,control,model)
raw = step.pRaw;
den = step.denominator;
mass = step.mass;
normalizationScalar = sum(lambdaNext(:).*raw(:))/(mass^2);

w1 = reshape(model.wQuad{1},[model.n1 1 1]);
w2 = reshape(model.wQuad{2},[1 model.n2 1]);
w3 = reshape(model.wQuad{3},[1 1 model.n3]);
lambdaRaw = lambdaNext/mass-normalizationScalar.*w1.*w2.*w3;
clear w1 w2 w3

lambdaNumerator = lambdaRaw./den;
lambdaNumerator(end,:,:) = 0;
lambdaNumerator(:,end,:) = 0;
lambdaNumerator(:,:,end) = 0;

% Transpose of the trilinear interpolation operator.
lambdaPrevious = localApplyAxis(lambdaNumerator,model.Winterp{1}.',1,model.n);
lambdaPrevious = localApplyAxis(lambdaPrevious,model.Winterp{2}.',2,model.n);
lambdaPrevious = localApplyAxis(lambdaPrevious,model.Winterp{3}.',3,model.n);

% Transpose of the three cumulative-trapezoid integral operators.
E1 = reshape(model.eX{1},[model.n1 1 1]); M1 = reshape(model.eMinusX{1},[model.n1 1 1]);
E2 = reshape(model.eX{2},[1 model.n2 1]); M2 = reshape(model.eMinusX{2},[1 model.n2 1]);
E3 = reshape(model.eX{3},[1 1 model.n3]); M3 = reshape(model.eMinusX{3},[1 1 model.n3]);

termT = localCumtrapzTranspose(M1.*lambdaNumerator,model.x{1},1);
lambdaPrevious = lambdaPrevious+model.dt*(model.km(1)/model.b(1))* ...
    E1.*reshape(control.c1,[1 model.n2 1]).*termT;
clear termT
termT = localCumtrapzTranspose(M2.*lambdaNumerator,model.x{2},2);
lambdaPrevious = lambdaPrevious+model.dt*(model.km(2)/model.b(2))* ...
    E2.*reshape(control.c2,[1 1 model.n3]).*termT;
clear termT
termT = localCumtrapzTranspose(M3.*lambdaNumerator,model.x{3},3);
lambdaPrevious = lambdaPrevious+model.dt*(model.km(3)/model.b(3))* ...
    E3.*reshape(control.c3,[model.n1 1 1]).*termT;
clear termT lambdaNumerator

% Derivatives of the normalized PIDE step. Compute one input derivative at
% a time to avoid retaining multiple extra 3-D arrays simultaneously.
d1 = reshape(control.dc1,[1 model.n2 1]);
Dnum = model.dt*(model.km(1)/model.b(1))*M1.* ...
    cumtrapz(model.x{1},E1.*d1.*Pprevious,1);
Dreal = (Dnum-raw.*(model.dt*model.km(1)*d1))./den;
Dreal(end,:,:) = 0; Dreal(:,end,:) = 0; Dreal(:,:,end) = 0;
grad1 = sum(lambdaRaw(:).*Dreal(:));
clear Dnum Dreal d1

d2 = reshape(control.dc2,[1 1 model.n3]);
Dnum = model.dt*(model.km(2)/model.b(2))*M2.* ...
    cumtrapz(model.x{2},E2.*d2.*Pprevious,2);
Dreal = (Dnum-raw.*(model.dt*model.km(2)*d2))./den;
Dreal(end,:,:) = 0; Dreal(:,end,:) = 0; Dreal(:,:,end) = 0;
grad2 = sum(lambdaRaw(:).*Dreal(:));
clear Dnum Dreal d2

d3 = reshape(control.dc3,[model.n1 1 1]);
Dnum = model.dt*(model.km(3)/model.b(3))*M3.* ...
    cumtrapz(model.x{3},E3.*d3.*Pprevious,3);
Dreal = (Dnum-raw.*(model.dt*model.km(3)*d3))./den;
Dreal(end,:,:) = 0; Dreal(:,end,:) = 0; Dreal(:,:,end) = 0;
grad3 = sum(lambdaRaw(:).*Dreal(:));
gradV = [grad1;grad2;grad3];
end

function out = localCumtrapzTranspose(Y,x,dim)
% Exact O(N) transpose of MATLAB's cumulative trapezoidal integration.
n = numel(x);
dx = diff(x(:));
diagWeight = zeros(n,1);
tailWeight = zeros(n,1);
tailWeight(1) = dx(1)/2;
for j = 2:n-1
    diagWeight(j) = dx(j-1)/2;
    tailWeight(j) = (dx(j-1)+dx(j))/2;
end
diagWeight(n) = dx(end)/2;
suffixAfter = flip(cumsum(flip(Y,dim),dim),dim)-Y;
shape = ones(1,3); shape(dim) = n;
out = reshape(diagWeight,shape).*Y+reshape(tailWeight,shape).*suffixAfter;
end

function B = localApplyAxis(A,M,dim,n)
switch dim
    case 1
        B = reshape(M*reshape(A,n(1),[]),n(1),n(2),n(3));
    case 2
        T = permute(A,[2 1 3]);
        T = reshape(M*reshape(T,n(2),[]),n(2),n(1),n(3));
        B = permute(T,[2 1 3]);
    case 3
        T = permute(A,[3 1 2]);
        T = reshape(M*reshape(T,n(3),[]),n(3),n(1),n(2));
        B = ipermute(T,[3 1 2]);
end
end

function [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
    localArmijoSearch(v,J,g,direction,P0,model,W,Nc,targetIdx,settings)
accepted = false;
vNew = v; JNew = J;
pathDirection = min(max(v+direction,0),1)-v;
projectionChanged = norm(pathDirection-direction,inf)> ...
    1e-10*max(1,norm(direction,inf));
directionNorm = norm(pathDirection,inf);
if ~isfinite(directionNorm) || directionNorm<=eps, return; end
alpha = min(settings.initialStep,settings.maxDecisionStep/directionNorm);
for ls = 1:settings.maxLineSearch
    candidate = min(max(v+alpha*pathDirection,0),1);
    step = candidate-v;
    directionalDerivative = g.'*step;
    if norm(step,inf)>1e-14 && directionalDerivative<0
        try
            candidateCost = localOCPCostOnly(candidate,P0,model,W,Nc,targetIdx);
        catch
            candidateCost = Inf;
        end
        if isfinite(candidateCost) && ...
                candidateCost<=J+settings.armijo*directionalDerivative
            accepted = true; vNew = candidate; JNew = candidateCost; return;
        end
    end
    alpha = alpha/2;
end
end

function [v,J,cache] = localSolveNCG(v0,P0,model,W,Nc,targetIdx,settings)
v = min(max(double(v0(:)),0),1);
[J,g,cache] = localOCPValueGradient(v,P0,model,W,Nc,targetIdx);
direction = -g;
for iter = 1:settings.maxIterations
    if localProjectedKKTResidual(v,g)<=settings.gradientTolerance, break; end
    feasible = min(max(v+direction,0),1)-v;
    if g.'*feasible>=-1e-12*max(1,norm(g)*norm(feasible))
        direction = -g;
        feasible = min(max(v+direction,0),1)-v;
    end
    if norm(feasible,inf)<=1e-14, break; end

    [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
        localArmijoSearch(v,J,g,direction,P0,model,W,Nc,targetIdx,settings);
    if ~accepted
        direction = -g;
        [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
            localArmijoSearch(v,J,g,direction,P0,model,W,Nc,targetIdx,settings);
    end
    if ~accepted, break; end

    clear cache
    [JNew,gNew,cacheNew] = localOCPValueGradient( ...
        vNew,P0,model,W,Nc,targetIdx);
    relCostChange = abs(JNew-J)/max(1,abs(J));
    y = gNew-g;
    if projectionChanged || mod(iter,numel(v))==0
        beta = 0;
    else
        dy = pathDirection.'*y;
        if dy>1e-14*max(1,norm(pathDirection)*norm(y))
            betaHZ = (y-2*pathDirection*(y.'*y/dy)).'*gNew/dy;
            if ~isfinite(betaHZ), betaHZ = 0; end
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
    v = vNew; J = JNew; g = gNew; cache = cacheNew; direction = directionNew;
    clear cacheNew
    if localProjectedKKTResidual(v,g)<=settings.gradientTolerance || ...
            relCostChange<=settings.costRelativeTolerance
        break;
    end
end
end

function residual = localProjectedKKTResidual(v,g)
tol = 1e-9;
violation = zeros(size(g));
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

function valid = localValidatePDFTrajectory(PDF,model,massTol,negativeTol)
valid = true;
for q = 2:numel(PDF)
    P = double(localGather(PDF{q}));
    if isempty(P) || any(~isfinite(P(:))) || min(P(:))<-negativeTol
        valid = false; return;
    end
    mass = localMass(P,model.x);
    if ~isfinite(mass) || mass<=0 || abs(mass-1)>massTol
        valid = false; return;
    end
end
end

function [score,dScore] = localTargetScoreGradient(P,idx)
P = double(localGather(P));
maxP = max(P(:));
if isempty(P) || any(~isfinite(P(:))) || ~isfinite(maxP) || maxP<=0
    error('Target score received an invalid probability distribution.');
end
pTarget = P(idx(1),idx(2),idx(3));
score = pTarget/maxP;
if nargout<2, return; end

dScore = zeros(size(P));
dScore(idx(1),idx(2),idx(3)) = 1/maxP;
tol = max(1e-13*abs(maxP),10*eps(maxP));
active = abs(P-maxP)<=tol;
nActive = max(1,nnz(active));
dScore(active) = dScore(active)-(pTarget/(maxP^2))/nActive;
end

function score = localTargetScore(P,idx)
if isa(P,'gpuArray')
    maxP = max(P(:));
    pTarget = P(idx(1),idx(2),idx(3));
    score = double(gather(pTarget/maxP));
else
    maxP = max(P(:));
    score = double(P(idx(1),idx(2),idx(3))/maxP);
end
if ~isfinite(score), error('Target score is not finite.'); end
end

function P = localInitialBackend(P0,model)
if model.useGPU
    if isa(P0,'gpuArray'), P = P0; else, P = gpuArray(P0); end
else
    P = double(localGather(P0));
end
end

function mass = localMass(P,x)
mass = trapz(x{3},trapz(x{2},trapz(x{1},P,1),2),3);
end

function w = localTrapWeights(x)
x = x(:); dx = diff(x); n = numel(x); w = zeros(n,1);
w(1) = dx(1)/2; w(end) = dx(end)/2;
if n>2, w(2:end-1) = (dx(1:end-1)+dx(2:end))/2; end
end

function useGPU = localGPUAvailable(minAvailableBytes)
useGPU = false;
try
    if gpuDeviceCount>0
        g = gpuDevice;
        useGPU = g.AvailableMemory>=minAvailableBytes;
    end
catch
    useGPU = false;
end
end

function y = localGather(x)
if isa(x,'gpuArray'), y = gather(x); else, y = x; end
end

function kappa = kappa_function(theta_c,h_c,theta_i,h_i,max_x,eps_kappa)
n = numel(theta_c);
if any([numel(h_c),numel(theta_i),numel(h_i),numel(max_x),numel(eps_kappa)]~=n)
    error('All kappa input vectors must have the same length.');
end
Ivals = logspace(-2,6,5000);
kappa = zeros(1,n);
for i = 1:n
    K = theta_c(i); H = h_c(i); Z = max_x(i);
    theta = theta_i(i); mu = h_i(i); target = 1-eps_kappa(i);
    f = @(I) K^H./(K^H+Z^H./(1+(I./theta).^mu));
    fValues = f(Ivals);
    idx = find((fValues(1:end-1)-target).*(fValues(2:end)-target)<0,1,'first');
    if isempty(idx), error('Could not bracket kappa for component %d.',i); end
    kappa(i) = fzero(@(I) f(I)-target,[Ivals(idx),Ivals(idx+1)]);
end
end

function plot_inducer_dynamics(I,n,W,dt)
Ts = W*dt; t = (0:n)'*Ts;
figure('WindowStyle','docked','Color','w');
stairs(t,[I(:,1);I(end,1)],'c--','LineWidth',2); hold on;
stairs(t,[I(:,2);I(end,2)],'m-','LineWidth',2);
stairs(t,[I(:,3);I(end,3)],'Color',[0 0.4470 0.7410],'LineWidth',2);
xlim([0 n*Ts]);
ylabel('$I$','Interpreter','latex','FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Inducer dynamics');
legend({'$I_1$','$I_2$','$I_3$'},'Interpreter','latex', ...
    'NumColumns',3,'Location','northeast'); box on; hold off;
end

function plot_cost_function(costFunction,W,dt)
t = (0:numel(costFunction)-1)'*(W*dt);
figure('WindowStyle','docked','Color','w');
plot(t,costFunction,'Color',[0 0.4470 0.7410],'LineWidth',3);
ylabel('$J(p_{\mathbf{u}})$','Interpreter','latex','FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Cost function evolution'); box on;
end

function out = ternary(condition,a,b)
if condition, out = a; else, out = b; end
end
