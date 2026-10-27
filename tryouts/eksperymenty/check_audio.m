[y, Fs] = audioread("SOAD_Toxicity_Daron.mp3");

y;

% sound(y, Fs);

tiledlayout(1,1);
nexttile;

t = (0:length(y)-1)/Fs;
plot(t, y);
grid minor;
axis on;

%nexttile;
% pitch(y, Fs)

clear y Fs;

