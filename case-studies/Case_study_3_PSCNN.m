function solution = Case_study_3_PSCNN()
% Three-gene stochastic oscillator: neural-network-assisted PSC.
% Required files in the same folder: PX0_CS3.mat and NN_PSC.mat.

%% Parameters
deltaT = 0.005;
Prot_mesh = [0 1000 250; 0 1000 250; 0 1000 250];
R_constants = [125 90 17.682200 1.0; ...
               100 110 17.682200 1.0; ...
               115 100 17.682200 1.0];

N_SIM = 3500;
W = 2;
targetPoint = [273 273 273];
sigmag = [10 10 10];
MAKE_PLOTS = true;

% Kappa parameters
theta_c = [200 200 200];
h_c = [8 9 7];
theta_i = [0.08 0.06 0.11];
h_i = [2 2 2];
eps_kappa = [0.01 0.01 0.01];
max_x = Prot_mesh(:,2).';
kappa = kappa_function(theta_c,h_c,theta_i,h_i,max_x,eps_kappa);
muI = h_i;

%% Initial distribution and neural network
scriptFolder = fileparts(mfilename('fullpath'));
initialFile = fullfile(scriptFolder,'PX0_CS3.mat');
if exist(initialFile,'file') ~= 2
    error('PX0_CS3.mat must be in the same folder as Case_study_3_PSCNN.m.');
end
[PX,T0] = load_initial_distribution(initialFile);

networkFile = fullfile(scriptFolder,'NN_PSC.mat');
if exist(networkFile,'file') ~= 2
    error('NN_PSC.mat must be in the same folder as Case_study_3_PSCNN.m.');
end
networkData = load(networkFile,'bestNet','ps_in');
if ~isfield(networkData,'bestNet') || ~isfield(networkData,'ps_in')
    error('NN_PSC.mat must contain bestNet and ps_in.');
end
bestNet = networkData.bestNet;
ps_in = networkData.ps_in;
clear networkData

%% PIDE model
useGPU = localGPUAvailable(2.0e9);
model = build_pide_model(Prot_mesh,deltaT,R_constants,kappa, ...
                         theta_i,muI,useGPU);
expectedSize = [model.n1 model.n2 model.n3];
if ~isequal(size(PX),expectedSize)
    error('PX0_CS3.mat has size %s; expected %s.', ...
        mat2str(size(PX)),mat2str(expectedSize));
end
if any(~isfinite(PX(:))) || any(PX(:)<0)
    error('The initial distribution must be finite and nonnegative.');
end
initialMass = localMass(PX,model.x);
if ~isfinite(initialMass) || initialMass<=0
    error('PX0_CS3.mat has non-positive or non-finite probability mass.');
end
PX = PX/initialMass;
if model.useGPU
    PX = gpuArray(PX);
end

%% Target distribution and target indices
TD = TargetDist(model.x,targetPoint,sigmag);
TD = TD/localMass(TD,model.x);  
[~,targetLinearIndex] = max(TD(:));
[mtd1,mtd2,mtd3] = ind2sub(size(TD),targetLinearIndex);
mtd = [mtd1 mtd2 mtd3];
if model.useGPU
    TD = gpuArray(TD);
end

% Eight ON/OFF combinations
states = dec2bin(0:7,3)-'0';
controlModels = cell(8,1);
for s = 1:8
    controlModels{s} = localFixedRegulation(kappa.*states(s,:),model);
end

%% Initial neural-network state and metrics
state_prev = [0 0 0];
[mpx,cost] = localDistributionMetrics(PX,mtd);
dist = mtd-mpx;
kl_div = KLdivergence(TD,PX);

inducers = zeros(N_SIM,3);
costFunction = zeros(N_SIM+1,1);
costFunction(1) = cost;

neuralStates = zeros(N_SIM,3);
selectedStates = zeros(N_SIM,3);
fallbackHistory = false(N_SIM,1);
maxIndexHistory = zeros(N_SIM+1,3);
distanceHistory = zeros(N_SIM+1,3);
klHistory = zeros(N_SIM+1,1);
maxIndexHistory(1,:) = mpx;
distanceHistory(1,:) = dist;
klHistory(1) = kl_div;

fallbackCount = 0;
reached = false;
k_target = NaN;
time_cpu_target = NaN;
time_wall_target = NaN;
cont_target = NaN;
reached_stable = false;
k_stable = NaN;
time_cpu_stable = NaN;
time_wall_stable = NaN;

%% PSCNN closed-loop control
tStart_cpu = cputime;
tStart_wall = tic;

for k = 1:N_SIM
    costold = cost;
    basePX = PX;

    % Neural-network input: [previous state, maximum index, target score,
    %                       index distance, KL divergence] (11 components).
    inputNN_raw = double([state_prev,mpx,cost,dist(:).',kl_div]);
    if numel(inputNN_raw) ~= 11
        error('The PSCNN input must contain exactly 11 components.');
    end
    inputNN_norm = mapstd('apply',inputNN_raw.',ps_in);
    state_pred_cont = bestNet(inputNN_norm);
    state_pred = reshape(round(state_pred_cont),1,[]);

    if numel(state_pred) ~= 3 || any(~isfinite(state_pred))
        error('The neural network must return three finite control components.');
    end
    [isValidPrediction,r_star] = ismember(state_pred,states,'rows');
    if ~isValidPrediction
        error('The neural network returned an invalid ON/OFF state: [%g %g %g].', ...
            state_pred(1),state_pred(2),state_pred(3));
    end
    neuralStates(k,:) = state_pred;

    % Evaluate the neural-network action first.
    PXnn = advance_distribution(basePX,controlModels{r_star},model,W);
    costNN = localTargetScore(PXnn,mtd);

    if costold > costNN
        % If the predicted action worsens the score, check all eight actions.
        % The NN candidate is reused; only the current best PDF is retained.
        fallbackCount = fallbackCount+1;
        fallbackHistory(k) = true;
        bestScore = -Inf;
        bestState = 0;
        bestPX = [];

        for s = 1:8
            if s == r_star
                candidate = PXnn;
            else
                candidate = advance_distribution(basePX,controlModels{s},model,W);
            end
            candidateScore = localTargetScore(candidate,mtd);

            % Strict comparison preserves MATLAB max's first-index tie rule.
            if candidateScore > bestScore
                bestScore = candidateScore;
                bestState = s;
                bestPX = candidate;
            end
            clear candidate
        end

        if bestState == 0 || isempty(bestPX)
            error('PSC fallback could not select an action at interval %d.',k);
        end
        PX = bestPX;
        cost = bestScore;
        state_prev = states(bestState,:);
        clear bestPX
    else
        % The NN action is accepted when it does not decrease the score.
        PX = PXnn;
        cost = costNN;
        bestState = r_star;
        state_prev = state_pred;
    end

    I = kappa.*states(bestState,:);
    inducers(k,:) = I;
    selectedStates(k,:) = states(bestState,:);
    costFunction(k+1) = cost;

    if ~reached && cost >= 0.999999
        reached = true;
        k_target = k;
        time_cpu_target = cputime-tStart_cpu;
        time_wall_target = toc(tStart_wall);
        cont_target = fallbackCount;
        fprintf('Target reached: k=%d, CPU=%.3f s, elapsed=%.3f s, fallbacks=%d\n', ...
            k_target,time_cpu_target,time_wall_target,cont_target);
    end

    if ~reached_stable && k >= 700 && cost >= 0.999999
        reached_stable = true;
        k_stable = k;
        time_cpu_stable = cputime-tStart_cpu;
        time_wall_stable = toc(tStart_wall);
        fprintf('Stable target reached: k=%d, CPU=%.3f s, elapsed=%.3f s\n', ...
            k_stable,time_cpu_stable,time_wall_stable);
    end

    % Update the features used by the network at the next control interval.
    [mpx,~] = localDistributionMetrics(PX,mtd);
    dist = mtd-mpx;
    kl_div = KLdivergence(TD,PX);
    maxIndexHistory(k+1,:) = mpx;
    distanceHistory(k+1,:) = dist;
    klHistory(k+1) = kl_div;

    clear basePX PXnn inputNN_raw inputNN_norm state_pred_cont
end

if model.useGPU
    wait(gpuDevice);
end
elapsedTime = toc(tStart_wall);
elapsedCPUTime = cputime-tStart_cpu;
finalPDF = double(localGather(PX));
finalScore = localTargetScore(finalPDF,mtd);
finalKL = KLdivergence(TD,PX);
clear TD PX bestNet ps_in controlModels

fprintf('Elapsed control time: %.3f seconds\n',elapsedTime);
fprintf('Final cost function value: %.10g\n',finalScore);
fprintf('Fallback evaluations: %d / %d\n',fallbackCount,N_SIM);

%% Plots
if MAKE_PLOTS
    plot_inducer_dynamics(inducers,N_SIM,W,deltaT);
    plot_cost_function(costFunction,W,deltaT);
    plot_final_distribution(finalPDF,model,N_SIM*W*deltaT);
end

%% Results
if isempty(T0)
    initialTime = 0;
else
    initialTime = T0(end);
end
solution.T = [initialTime; initialTime+N_SIM*W*deltaT];
solution.x = model.x;
solution.PTX = finalPDF;
solution.Inducers = inducers;
solution.CostFunction = costFunction;
solution.ElapsedTime = elapsedTime;
solution.ElapsedCPUTime = elapsedCPUTime;
solution.TargetReached = reached;
solution.k_target = k_target;
solution.time_cpu_target = time_cpu_target;
solution.time_wall_target = time_wall_target;
solution.cont_target = cont_target;
solution.StableTargetReached = reached_stable;
solution.k_stable = k_stable;
solution.time_cpu_stable = time_cpu_stable;
solution.time_wall_stable = time_wall_stable;
solution.TargetPoint = targetPoint;
solution.TargetIndex = mtd;
solution.TargetGridPoint = [model.x{1}(mtd1),model.x{2}(mtd2),model.x{3}(mtd3)];
solution.Kappa = kappa;
solution.NeuralStates = neuralStates;
solution.SelectedStates = selectedStates;
solution.FallbackHistory = fallbackHistory;
solution.FallbackCount = fallbackCount;
solution.MaxIndexHistory = maxIndexHistory;
solution.DistanceHistory = distanceHistory;
solution.KLHistory = klHistory;
solution.FinalKL = finalKL;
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
    error('PX0_CS3.mat must contain PX0, PX, or solution.PTX{end}.');
end
P = double(localGather(P));
clear P0 S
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
model.useGPU = useGPU;

for d = 1:3
    model.n(d) = mesh(d,3)+1;
    model.x{d} = linspace(mesh(d,1),mesh(d,2),model.n(d));
    model.eX{d} = exp(model.x{d}/model.b(d));
    model.eMinusX{d} = exp(-model.x{d}/model.b(d));
    q = model.x{d}*exp(dt*model.gamma(d));
    valid = q>=model.x{d}(1) & q<=model.x{d}(end);
    lo = floor((q-model.x{d}(1))/(model.x{d}(2)-model.x{d}(1)))+1;
    lo = min(max(lo,1),model.n(d)-1);
    a = (q-model.x{d}(lo))./(model.x{d}(lo+1)-model.x{d}(lo));
    a = min(max(a,0),1);
    w0 = 1-a;
    w1 = a;
    w0(~valid) = 0;
    w1(~valid) = 0;
    model.lo{d} = lo;
    model.w0{d} = w0;
    model.w1{d} = w1;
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
model.n1 = model.n(1);
model.n2 = model.n(2);
model.n3 = model.n(3);
end

function control = localFixedRegulation(I,model)
f = 1./(1+(I./model.thetaI).^model.nuI);
Kpow = model.K.^model.H;
sig1 = Kpow(1)./(Kpow(1)+model.x{2}.^model.H(1)*f(1));
sig2 = Kpow(2)./(Kpow(2)+model.x{3}.^model.H(2)*f(2));
sig3 = Kpow(3)./(Kpow(3)+model.x{1}.^model.H(3)*f(3));
control.c1 = model.eps1*(1-sig1)+model.eps2*sig1;
control.c2 = model.eps1*(1-sig2)+model.eps2*sig2;
control.c3 = model.eps1*(1-sig3)+model.eps2*sig3;
end

function P = advance_distribution(P,control,model,nSteps)
for j = 1:nSteps
    P = localPIDEForwardStep(P,control,model,false,false);
end
end

function [Pnew,cache] = localPIDEForwardStep(P,control,model,storeCache,forceCPU)
if nargin<5, forceCPU = false; end
useGPU = model.useGPU && ~forceCPU;
if useGPU
    if ~isa(P,'gpuArray'), P = gpuArray(P); end
    x = model.xg;
    eX = model.eXg;
    eMinusX = model.eMinusXg;
    w0 = model.w0g;
    w1 = model.w1g;
    c1 = reshape(gpuArray(control.c1),[1 model.n2 1]);
    c2 = reshape(gpuArray(control.c2),[1 1 model.n3]);
    c3 = reshape(gpuArray(control.c3),[model.n1 1 1]);
else
    P = double(localGather(P));
    x = model.x;
    eX = model.eX;
    eMinusX = model.eMinusX;
    w0 = model.w0;
    w1 = model.w1;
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

E1 = reshape(eX{1},[model.n1 1 1]);
M1 = reshape(eMinusX{1},[model.n1 1 1]);
E2 = reshape(eX{2},[1 model.n2 1]);
M2 = reshape(eMinusX{2},[1 model.n2 1]);
E3 = reshape(eX{3},[1 1 model.n3]);
M3 = reshape(eMinusX{3},[1 1 model.n3]);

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
raw(end,:,:) = 0;
raw(:,end,:) = 0;
raw(:,:,end) = 0;
clear Pbar
mass = localMass(raw,x);
mass = double(localGather(mass));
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

function [mpx,score] = localDistributionMetrics(P,targetIdx)
if isa(P,'gpuArray')
    [maxP,maxIndex] = max(P(:));
    targetValue = P(targetIdx(1),targetIdx(2),targetIdx(3));
    maxP = double(gather(maxP));
    maxIndex = double(gather(maxIndex));
    targetValue = double(gather(targetValue));
else
    [maxP,maxIndex] = max(P(:));
    targetValue = P(targetIdx(1),targetIdx(2),targetIdx(3));
end
if ~isfinite(maxP) || maxP<=0
    error('The probability distribution has a non-positive or non-finite maximum.');
end
[a,b,c] = ind2sub(size(P),maxIndex);
mpx = [a b c];
score = targetValue/maxP;
end

function score = localTargetScore(P,idx)
if isa(P,'gpuArray')
    maxP = max(P(:));
    targetValue = P(idx(1),idx(2),idx(3));
    score = double(gather(targetValue/maxP));
else
    maxP = max(P(:));
    score = double(P(idx(1),idx(2),idx(3))/maxP);
end
if ~isfinite(score) || double(localGather(maxP))<=0
    error('The probability distribution has a non-positive or non-finite maximum.');
end
end

function TD = TargetDist(x,x0g,sigmag)
[X1,X2] = ndgrid(x{1},x{2});
base = ((X1-x0g(1))/sigmag(1)).^2 + ...
       ((X2-x0g(2))/sigmag(2)).^2;
TD = zeros(numel(x{1}),numel(x{2}),numel(x{3}));
for k = 1:numel(x{3})
    zterm = ((x{3}(k)-x0g(3))/sigmag(3)).^2;
    TD(:,:,k) = exp(-(base+zterm)/2);
end
normalizer = TD;
for d = 1:3
    normalizer = trapz(x{d},normalizer);
end
TD = TD/normalizer;
end

function kl_div = KLdivergence(TD,PX)
assert(isequal(size(TD),size(PX)), ...
    'Target and controlled distributions must have identical dimensions.');
valid = TD>0 & PX>0;
if isa(PX,'gpuArray') || isa(TD,'gpuArray')
    td = TD(valid);
    px = PX(valid);
    if isempty(td)
        kl_div = 0;
    else
        value = sum(td.*log(td./px));
        kl_div = double(gather(value));
    end
else
    td = TD(valid);
    px = PX(valid);
    if isempty(td)
        kl_div = 0;
    else
        kl_div = sum(td.*log(td./px));
    end
end
kl_div = max(double(kl_div),0);
end

function mass = localMass(P,x)
mass = trapz(x{3},trapz(x{2},trapz(x{1},P,1),2),3);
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
if isa(x,'gpuArray')
    y = gather(x);
else
    y = x;
end
end

function kappa = kappa_function(theta_c,h_c,theta_i,h_i,max_x,eps_kappa)
n = numel(theta_c);
if any([numel(h_c),numel(theta_i),numel(h_i),numel(max_x),numel(eps_kappa)]~=n)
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

function plot_inducer_dynamics(I,N_SIM,W,dt)
Ts = W*dt;
t = (0:N_SIM)'*Ts;
figure('WindowStyle','docked','Color','w');
stairs(t,[I(:,1);I(end,1)],'c--','LineWidth',2); hold on;
stairs(t,[I(:,2);I(end,2)],'m-','LineWidth',2);
stairs(t,[I(:,3);I(end,3)],'Color',[0 0.4470 0.7410],'LineWidth',2);
xlim([0 N_SIM*Ts]);
ylabel('$I$','Interpreter','latex','FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Inducer dynamics');
legend({'$I_1$','$I_2$','$I_3$'},'Interpreter','latex', ...
    'NumColumns',3,'Location','northeast');
box on;
hold off;
end

function plot_cost_function(costFunction,W,dt)
t = (0:numel(costFunction)-1)'*(W*dt);
figure('WindowStyle','docked','Color','w');
plot(t,costFunction,'Color',[0 0.4470 0.7410],'LineWidth',3);
ylabel('$J(p_{\mathbf{u}})$','Interpreter','latex','FontWeight','bold');
xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
title('Cost function evolution');
box on;
end

function plot_final_distribution(finalPDF,model,finalTime)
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
    % isosurface uses columns as X and rows as Y; map them to Protein 1/2.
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
title(sprintf('Final Controlled Distribution at $t = %.3f$',finalTime), ...
    'Interpreter','latex');
box on;
hold off;
end
