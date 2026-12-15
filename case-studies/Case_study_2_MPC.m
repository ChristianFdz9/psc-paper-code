function solution = Case_study_2_MPC()
% Case study 2: receding-horizon MPC for the stochastic toggle switch.
% PX0_CS2.mat must be in the same folder as this file.

%% Settings
MAKE_PLOTS = true;
USE_GPU_FORWARD_IF_AVAILABLE = true;

N_SIM = 100;
W = 20;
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

if any([N_SIM,W,MPC_NC] < 1) || any([N_SIM,W,MPC_NC] ~= floor([N_SIM,W,MPC_NC]))
    error('N_SIM, W and MPC_NC must be positive integers.');
end

%% Initial distribution
scriptFolder = fileparts(mfilename('fullpath'));
initialFile = fullfile(scriptFolder,'PX0_CS2.mat');
if exist(initialFile,'file') ~= 2
    error('PX0_CS2.mat must be in the same folder as Case_study_2_MPC.m.');
end
PX_initial = localLoadInitialPDF(initialFile);

%% Model and discretization
dato.n_gene = 2;
dato.R_constants = [10 100 10 1.0; 10 100 10 1.0];
SLdato.Prot_mesh = [0 300 300; 0 300 300];
SLdato.deltaT = 0.005;

x1 = linspace(SLdato.Prot_mesh(1,1),SLdato.Prot_mesh(1,2), ...
              SLdato.Prot_mesh(1,3)+1);
x2 = linspace(SLdato.Prot_mesh(2,1),SLdato.Prot_mesh(2,2), ...
              SLdato.Prot_mesh(2,3)+1);
if ~isequal(size(PX_initial),[numel(x1),numel(x2)])
    error('PX0 has size %s; expected %d-by-%d from Prot_mesh.', ...
        mat2str(size(PX_initial)),numel(x1),numel(x2));
end
if any(~isfinite(PX_initial(:))) || any(PX_initial(:)<0)
    error('PX0 contains non-finite or negative values.');
end

massWeights1 = localTrapWeights(x1);
massWeighCS2 = localTrapWeights(x2);
initialMass = sum(sum((massWeights1*massWeighCS2.').*PX_initial));
if ~isfinite(initialMass) || initialMass <= 0
    error('PX0 has non-positive or non-finite probability mass.');
end
PX_initial = PX_initial/initialMass;

[~,targetRow] = min(abs(x1-47));
[~,targetCol] = min(abs(x2-47));

%% Inducer limits and PIDE time step
theta_c = [40 40];
h_c = [4 4];
theta_i = [0.1 0.1];
h_i = [2 2];
max_x = [x1(end),x2(end)];
epsilon_kappa = [0.01 0.01];
kappa = localKappaFunction(theta_c,h_c,theta_i,h_i,max_x,epsilon_kappa);
kappa = kappa(:).';
if numel(kappa)<2 || any(~isfinite(kappa(1:2))) || any(kappa(1:2)<=0)
    error('Invalid inducer saturation limits.');
end
kappa = kappa(1:2);

deltaTPIDE = double(SLdato.deltaT);
if ~isfinite(deltaTPIDE) || deltaTPIDE<=0
    error('Invalid PIDE integration step.');
end
Ts = W*deltaTPIDE;

useGPU = false;
if USE_GPU_FORWARD_IF_AVAILABLE
    try
        useGPU = (gpuDeviceCount>0);
    catch
        useGPU = false;
    end
end
model = localBuildCS2Model(dato,x1,x2,deltaTPIDE,kappa,useGPU);
P0 = localInitialBackend(PX_initial,model);

%% MPC settings and initial warm start
vWarm = 0.25*ones(2*MPC_NC,1);
settings.maxIterations = NCG_MAX_ITER;
settings.maxLineSearch = NCG_MAX_LINESEARCH;
settings.gradientTolerance = NCG_GRAD_TOL;
settings.costRelativeTolerance = NCG_COST_REL_TOL;
settings.armijo = NCG_ARMIJO;
settings.initialStep = NCG_INITIAL_STEP;
settings.maxDecisionStep = NCG_MAX_DECISION_STEP;
settings.betaMax = NCG_BETA_MAX;

I_applied = nan(N_SIM,2);
scoreHistory = nan(N_SIM,1);
completedIntervals = 0;
failureReason = '';

fprintf('Starting CS2 MPC: %d intervals, dt=%.4g, Ts=%.4g (%s forward).\n', ...
    N_SIM,deltaTPIDE,Ts,ternary(useGPU,'GPU','CPU'));

%% Closed-loop receding-horizon MPC
controlTimer = tic;

for k = 1:N_SIM
    try
        [vOpt,Jopt,cache] = localSolveNCG( ...
            vWarm,P0,model,W,MPC_NC,targetRow,targetCol,settings);
    catch ME
        fprintf(2,'NCG failed at interval %d: %s\n',k,ME.message);
        vOpt = vWarm;
        Jopt = NaN;
        cache = [];
    end

    % Check feasibility of the optimizer result and its predicted PDF path.
    candidateBoundsOK = all(isfinite(vOpt)) && ...
        all(vOpt>=-1e-10) && all(vOpt<=1+1e-10);
    candidatePDFOK = false;
    if candidateBoundsOK && ~isempty(cache) && isfield(cache,'PDF')
        candidatePDFOK = localValidatePDFTrajectory( ...
            cache.PDF,model,PDF_MASS_TOL,PDF_NEGATIVE_TOL);
    end

    % If necessary, apply the previous feasible warm-start sequence.
    if ~candidateBoundsOK || ~candidatePDFOK || ~isfinite(Jopt)
        try
            [Jwarm,~,cacheWarm] = localCS2OCPValueGradient( ...
                vWarm,P0,model,W,MPC_NC,targetRow,targetCol);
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

    % Apply only the first optimized control block.
    Vopt = reshape(vOpt(:),2,MPC_NC).';
    Uopt = model.kappa.*Vopt.^(1./model.muI);
    Inow = Uopt(1,:);
    controlBoundsOK = all(isfinite(Inow)) && ...
        all(Inow>=-1e-10) && all(Inow<=model.kappa.*(1+1e-10));
    if ~controlBoundsOK
        failureReason = sprintf('Applied input bounds violated at interval %d.',k);
        fprintf('\nSTOP: %s\n',failureReason);
        break;
    end

    P0 = localEnsureBackend(cache.PDF{W+1},model);
    I_applied(k,:) = Inow;

    if MPC_NC==1
        scoreHistory(k) = -Jopt;
    else
        scoreHistory(k) = localCS2PSC_B_Gradient( ...
            cache.PDF{W+1},targetRow,targetCol);
    end
    completedIntervals = k;

    if MPC_NC>1
        Vshift = [Vopt(2:end,:);Vopt(end,:)];
        vWarm = reshape(Vshift.',[],1);
    else
        vWarm = vOpt;
    end
end

if useGPU
    try
        wait(gpuDevice);
    catch
    end
end
elapsedControlTime = toc(controlTimer);

%% Final values
n = completedIntervals;
I_applied = I_applied(1:n,:);
scoreHistory = scoreHistory(1:n);
finalPDF = double(localGather(P0));
if n>0
    finalScore = localCS2PSC_B_Gradient(finalPDF,targetRow,targetCol);
else
    finalScore = NaN;
end

fprintf('\nElapsed control time: %.3f seconds\n',elapsedControlTime);
fprintf('Final cost function value: %.10g\n',finalScore);
if ~isempty(failureReason)
    fprintf('Termination: %s\n',failureReason);
end

%% Plots
if MAKE_PLOTS
    if n>0
        timeEdges = (0:n)'*Ts;
        figure('WindowStyle','docked');
        stairs(timeEdges,[I_applied(:,1);I_applied(end,1)], ...
            'c--','LineWidth',2);
        hold on;
        stairs(timeEdges,[I_applied(:,2);I_applied(end,2)], ...
            'Color',[1 0 1],'LineWidth',2);
        xlim([0,n*Ts]);
        ylabel('$I$','Interpreter','latex','FontWeight','bold');
        xlabel('$\tau$','Interpreter','latex','FontWeight','bold');
        legend({'$I_1$','$I_2$'},'Interpreter','latex', ...
            'NumColumns',2,'Location','northeast');
        box on;
        hold off;

        costTime = linspace(0,n*Ts,n).';
        figure('WindowStyle','docked');
        plot(costTime,scoreHistory,'Color',[0 0.4470 0.7410],'LineWidth',3);
        ylabel('$J(p_\mathbf{u})$','Interpreter','latex', ...
            'FontWeight','bold');
        xlabel('$\tau$','Interpreter','latex', ...
            'FontWeight','bold');
        box on;
    end

    figure('WindowStyle','docked');
    mesh(model.X1,model.X2,finalPDF);
    xlabel('Protein 1');
    ylabel('Protein 2');
    zlabel('Probability');
    title('Final joint probability distribution');
    box on;
end

%% Return complete results
solution.T = (0:n)'*Ts;
solution.x = {x1,x2};
solution.Xgrid = {model.X1,model.X2};
solution.PTX = finalPDF;
solution.Inducers = I_applied;
solution.CostFunction = scoreHistory;
solution.ElapsedTime = elapsedControlTime;
solution.CompletedIntervals = n;
solution.FailureReason = failureReason;

solution.TargetPoint = [47 47];
solution.TargetIndex = [targetRow targetCol];
solution.Kappa = kappa;

solution.MPCParameters.N_SIM = N_SIM;
solution.MPCParameters.W = W;
solution.MPCParameters.MPC_NC = MPC_NC;
solution.MPCParameters.deltaTPIDE = deltaTPIDE;
solution.MPCParameters.Ts = Ts;
solution.MPCParameters.NCG_MAX_ITER = NCG_MAX_ITER;

%% Save complete results
resultsFile = fullfile(scriptFolder,'Case_study_2_MPC_results.mat');
save(resultsFile,'solution','-v7.3');

fprintf('Results saved to: %s\n',resultsFile);

end

%% ========================================================================
% Local functions
% ========================================================================

function P = localLoadInitialPDF(fileName)
S = load(fileName);

if isfield(S,'PX0')
    P = S.PX0;
elseif isfield(S,'PX')
    P = S.PX;
elseif isfield(S,'solution')
    sol = S.solution;
    if ~isstruct(sol) || ~isfield(sol,'PTX') || isempty(sol.PTX)
        error('solution in PX0_CS2.mat must contain a non-empty PTX field.');
    end
    if iscell(sol.PTX), P = sol.PTX{end}; else, P = sol.PTX; end
else
    error('PX0_CS2.mat must contain PX0, PX, or solution.PTX.');
end

P = double(localGather(P));
end

function model = localBuildCS2Model(dato,x1,x2,dt,kappa,useGPU)

model = struct();
model.dt = dt;
model.n1 = numel(x1);
model.n2 = numel(x2);
model.useGPU = useGPU;
model.kappa = kappa(:).';
model.muI = [2 2];
model.thetaI = [0.1 0.1];
model.K12 = 40;  
model.K21 = 40;  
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
    error('Invalid kinetic constants in dato.R_constants.');
end

model.x1 = double(x1(:).');
model.x2 = double(x2(:).');
dx1 = diff(model.x1);
dx2 = diff(model.x2);
if any(dx1<=0) || any(dx2<=0)
    error('Protein meshes must be strictly increasing.');
end
if max(abs(dx1-dx1(1)))>1e-10*max(1,abs(dx1(1))) || ...
        max(abs(dx2-dx2(1)))>1e-10*max(1,abs(dx2(1)))
    error('CS2 exact interpolation operators require the uniform linspace meshes from SLdato.');
end

[model.X1,model.X2] = ndgrid(model.x1,model.x2);
model.Xbar1 = model.X1*exp(dt*model.gamma1);
model.Xbar2 = model.X2*exp(dt*model.gamma2);

model.expX1 = exp(model.X1/model.b1);
model.expMinusX1 = exp(-model.X1/model.b1);
model.expX2 = exp(model.X2/model.b2);
model.expMinusX2 = exp(-model.X2/model.b2);
model.expX1(isinf(model.expX1)) = realmax('double');
model.expX2(isinf(model.expX2)) = realmax('double');
model.expMinusX1(isinf(model.expMinusX1)) = realmax('double');
model.expMinusX2(isinf(model.expMinusX2)) = realmax('double');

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
    catch ME
        fprintf(2,'GPU forward setup failed (%s). Falling back to CPU.\n',ME.message);
        model.useGPU = false;
        gpuFields = {'x1g','x2g','X1g','X2g','Xbar1g','Xbar2g', ...
                     'expX1g','expMinusX1g','expX2g','expMinusX2g'};
        model = rmfield(model,intersect(fieldnames(model),gpuFields));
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

function W = localBuildBilinearInterpolationMatrix(x1,x2,Xq1,Xq2)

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
    W = sparse(N,N);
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
W = sparse(rr,cc,vv,N,N);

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

function [c1,c2,dc1dv1,dc2dv2] = localCS2Regulation(vPair,model,forceCPU)

if nargin<3
    forceCPU = false;
end
v1 = min(max(double(vPair(1)),0),1);
v2 = min(max(double(vPair(2)),0),1);

if model.useGPU && ~forceCPU
    X1 = model.X1g;
    X2 = model.X2g;
else
    X1 = model.X1;
    X2 = model.X2;
end

scale1 = (model.kappa(1)/model.thetaI(1))^model.muI(1);
scale2 = (model.kappa(2)/model.thetaI(2))^model.muI(2);
r1 = scale1*v1;
r2 = scale2*v2;
f1 = 1/(1+r1);
f2 = 1/(1+r2);
df1dv1 = -scale1/(1+r1)^2;
df2dv2 = -scale2/(1+r2)^2;

KH12 = model.K12^model.H;
X2H = X2.^model.H;
den12 = KH12+X2H.*f1;
rho12 = KH12./den12;
c1 = rho12+model.eps1*(1-rho12);
drhodv1 = -(KH12.*X2H)./(den12.^2).*df1dv1;
dc1dv1 = (1-model.eps1).*drhodv1;

KH21 = model.K21^model.H;
X1H = X1.^model.H;
den21 = KH21+X1H.*f2;
rho21 = KH21./den21;
c2 = rho21+model.eps2*(1-rho21);
drhodv2 = -(KH21.*X1H)./(den21.^2).*df2dv2;
dc2dv2 = (1-model.eps2).*drhodv2;


end

function [pNew,cache] = localCS2ForwardStep(pOld,vPair,model,storeCache)

if nargin<4
    storeCache = false;
end

if model.useGPU
    [c1,c2] = localCS2Regulation(vPair,model,false);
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
    massGPU = trapz(model.x2g,trapz(model.x1g,pRaw,1),2);
    mass = double(gather(massGPU));
    if ~isfinite(mass) || mass<=0
        error('CS2 PIDE produced non-positive or non-finite PDF mass.');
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
    [c1,c2] = localCS2Regulation(vPair,model,true);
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
        error('CS2 PIDE produced non-positive or non-finite PDF mass.');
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

function [B,dBdP] = localCS2PSC_B_Gradient(P,targetRow,targetCol)
%   M1 = sum(P,2);  M2 = sum(P,1);
%   B  = M1(targetRow)/max(M1) + M2(targetCol)/max(M2).

P = double(localGather(P));
if any(~isfinite(P(:)))
    error('CS2 PSC B index received a non-finite PDF.');
end

M1 = sum(P,2);
M2 = sum(P,1);
maxM1 = max(M1(:));
maxM2 = max(M2(:));
if ~isfinite(maxM1) || ~isfinite(maxM2) || maxM1<=0 || maxM2<=0
    error('CS2 PSC B index has a non-positive marginal maximum.');
end

B1 = M1(targetRow)/maxM1;
B2 = M2(targetCol)/maxM2;
B = B1+B2;

if nargout < 2
    return;
end

tol1 = max(1e-13*abs(maxM1),10*eps(maxM1));
tol2 = max(1e-13*abs(maxM2),10*eps(maxM2));
active1 = abs(M1-maxM1)<=tol1;
active2 = abs(M2-maxM2)<=tol2;
nActive1 = max(1,nnz(active1));
nActive2 = max(1,nnz(active2));
dBdP = zeros(size(P));
dBdP(targetRow,:) = dBdP(targetRow,:)+1/maxM1;
dBdP(:,targetCol) = dBdP(:,targetCol)+1/maxM2;
mask1 = repmat(double(active1)/nActive1,1,size(P,2));
mask2 = repmat(double(active2(:).')/nActive2,size(P,1),1);
dBdP = dBdP-(M1(targetRow)/(maxM1^2))*mask1 ...
             -(M2(targetCol)/(maxM2^2))*mask2;

end

function [J,g,cache] = localCS2OCPValueGradient(v,P0,model,W,Nc,targetRow,targetCol)

% Receding-horizon OCP with the same terminal criterion as CS2 PSC:
%   min J(v) = -B_CS2(P_N), where P_N is the PDF after Nc*W PIDE steps.
% For the benchmark configuration Nc=1, P_N is exactly the predicted PDF
% at the end of the next PSC sampling/actuation interval.

v = min(max(double(v(:)),0),1);
V = reshape(v,2,Nc).';
nSteps = Nc*W;
PDF = cell(nSteps+1,1);
stepCache = cell(nSteps,1);
PDF{1} = localInitialBackend(P0,model);

for q = 1:nSteps
    block = ceil(q/W);
    [PDF{q+1},stepCache{q}] = localCS2ForwardStep( ...
        PDF{q},V(block,:),model,true);
end

Pterminal = double(localGather(PDF{end}));
[Bterminal,dBdPTerminal] = localCS2PSC_B_Gradient( ...
    Pterminal,targetRow,targetCol);
J = -Bterminal;

% Exact discrete adjoint of the terminal objective.
lambda = -dBdPTerminal;
g = zeros(2*Nc,1);

for q = nSteps:-1:1
    block = ceil(q/W);
    Pprevious = double(localGather(PDF{q}));
    [lambdaPrevious,gradPair] = localCS2ReverseStep( ...
        lambda,Pprevious,stepCache{q},model,V(block,:));
    idx = 2*block-1:2*block;
    g(idx) = g(idx)+gradPair(:);
    lambda = lambdaPrevious;
end

cache.PDF = PDF;

end

function J = localCS2OCPCostOnly(v,P0,model,W,Nc,targetRow,targetCol)

% Objective-only evaluation used by the Armijo line search.
% It is the negative PSC score of the terminal predicted PDF.

v = min(max(double(v(:)),0),1);
V = reshape(v,2,Nc).';
P = localInitialBackend(P0,model);
for q = 1:Nc*W
    block = ceil(q/W);
    [P,~] = localCS2ForwardStep(P,V(block,:),model,false);
end
Bterminal = localCS2PSC_B_Gradient(P,targetRow,targetCol);
J = -Bterminal;

end

function [lambdaPrevious,gradPair] = localCS2ReverseStep(lambdaNext,Pprevious,step,model,vPair)

raw = step.pRaw;
denominator = step.denominator;
mass = step.mass;
normalizationScalar = sum(lambdaNext(:).*raw(:))/(mass^2);
lambdaRaw = lambdaNext/mass-model.massWeightsMatrix*normalizationScalar;

lambdaNumerator = (lambdaRaw.*model.mask)./denominator;
[c1,c2,dc1dv1,dc2dv2] = localCS2Regulation(vPair,model,true);

interpTranspose = reshape(model.Winterp.'*lambdaNumerator(:),model.n1,model.n2);
L1Transpose = model.km1/model.b1.*model.expX1.*c1.* ...
    (model.C1.'*(model.expMinusX1.*lambdaNumerator));
L2Transpose = model.km2/model.b2.*model.expX2.*c2.* ...
    ((model.expMinusX2.*lambdaNumerator)*model.C2);
lambdaPrevious = interpTranspose+model.dt*(L1Transpose+L2Transpose);

numerator = raw.*denominator;
L1v = model.km1/model.b1.*model.expMinusX1.* ...
    (model.C1*(model.expX1.*dc1dv1.*Pprevious));
L2v = model.km2/model.b2.*model.expMinusX2.* ...
    ((model.expX2.*dc2dv2.*Pprevious)*model.C2.');
dNumerator1 = model.dt*L1v;
dNumerator2 = model.dt*L2v;
dDenominator1 = model.dt*model.km1*dc1dv1;
dDenominator2 = model.dt*model.km2*dc2dv2;
dRaw1 = model.mask.*(dNumerator1./denominator- ...
    numerator.*dDenominator1./(denominator.^2));
dRaw2 = model.mask.*(dNumerator2./denominator- ...
    numerator.*dDenominator2./(denominator.^2));
gradPair = [sum(lambdaRaw(:).*dRaw1(:)); ...
            sum(lambdaRaw(:).*dRaw2(:))];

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

function [v,J,cache] = localSolveNCG(v0,P0,model,W,Nc,targetRow,targetCol,settings)

v = min(max(double(v0(:)),0),1);
[J,g,cache] = localCS2OCPValueGradient(v,P0,model,W,Nc,targetRow,targetCol);
direction = -g;

for iter = 1:settings.maxIterations
    kkt = localProjectedKKTResidual(v,g);
    if kkt<=settings.gradientTolerance
        break;
    end

    feasibleDirection = min(max(v+direction,0),1)-v;
    descentThreshold = 1e-12*max(1,norm(g)*norm(feasibleDirection));
    if g.'*feasibleDirection >= -descentThreshold
        direction = -g;
        feasibleDirection = min(max(v+direction,0),1)-v;
    end
    if norm(feasibleDirection,inf)<=1e-14
        break;
    end

    [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
        localCS2ArmijoSearch(v,J,g,direction,P0,model,W,Nc, ...
                             targetRow,targetCol,settings);
    if ~accepted
        direction = -g;
        [accepted,vNew,JNew,pathDirection,projectionChanged] = ...
            localCS2ArmijoSearch(v,J,g,direction,P0,model,W,Nc, ...
                                 targetRow,targetCol,settings);
    end
    if ~accepted
        break;
    end

    [JNew,gNew,cacheNew] = localCS2OCPValueGradient( ...
        vNew,P0,model,W,Nc,targetRow,targetCol);
    relCostChange = abs(JNew-J)/max(1,abs(J));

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
    if gNew.'*feasibleNext >= -1e-12*max(1,norm(gNew)*norm(feasibleNext))
        directionNew = -gNew;
    end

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
    localCS2ArmijoSearch(v,J,g,direction,P0,model,W,Nc,targetRow,targetCol,settings)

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
            candidateCost = localCS2OCPCostOnly(candidate,P0,model,W,Nc, ...
                targetRow,targetCol);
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
            min(P(:)) < -negativeTol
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
n = length(theta_c);
if any([length(h_c),length(theta_i),length(h_i),length(max_x),length(epsVal)] ~= n)
    error('All kappa input vectors must have the same length.');
end
I_vals = logspace(-2,6,5000);
kappa = NaN(1,n);
for i = 1:n
    K = theta_c(i); H = h_c(i); Z = max_x(i);
    theta = theta_i(i); mu = h_i(i); epsilon = epsVal(i);
    F = @(I) 1./(1+(I./theta).^mu);
    f = @(I) K^H./(K^H+Z^H.*F(I));
    kappa(i) = localKappaSolver(f,1-epsilon,I_vals);
end
end

function sol = localKappaSolver(f,target,I_vals)
fVals = f(I_vals);
diffs = fVals-target;
idx = find(diffs(1:end-1).*diffs(2:end)<0,1);
if isempty(idx)
    warning('No interval found where kappa function crosses %.3f.',target);
    sol = NaN;
    return;
end
sol = fzero(@(I) f(I)-target,[I_vals(idx),I_vals(idx+1)]);
end
