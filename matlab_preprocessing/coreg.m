%% Clean up all the mess
clear all; clc;
%% User inputs
% MINI-RF Instrument inputs
path_miniRF     = "/Users/tsa/Documents - planck/data/rainer-gamma/miniRF";        % Path to downloaded miniRF files
imageFile       = "lsz_03373_2TT_eku_10n305_v1.img";                        % Replace imageFile name with TT where categories are supposed to be e.g. 's1'
labelFile       = "lsz_03373_2TT_eku_10n305_v1.lbl";                        % Replace LabelFile name with TT where categories are supposed to be e.g. 's1'

% M^3 inputs
path_m3         = '/Users/tsa/Documents - planck/data/rainer-gamma/m3/rainer_gamma_03373_normalisation';
matfile         = "registered_data.mat";

%% contruct paths
miniRF_categories = {'s1', 's2', 's3', 's4', 'sc', 'cp', 'oc'};
miniRF_img_path = fullfile(path_miniRF, 's1', replace(imageFile, "TT", miniRF_categories(1)));
miniRF_lbl_path = fullfile(path_miniRF, 's1', replace(labelFile, "TT", miniRF_categories(1)));
m3_file = fullfile(path_m3, matfile);
addpath(path_m3);

%% Read miniRF file
disp("Loading miniRF file ...");
keywords = {'LINES', 'LINE_SAMPLES', 'BANDS'};
sizes = readLabel(miniRF_lbl_path, keywords);
sze = [str2num(cell2mat(sizes(1))), str2num(cell2mat(sizes(2))), str2num(cell2mat(sizes(3)))];

miniRF_img = multibandread(miniRF_img_path, sze, "float32", 0, "bsq", "ieee-le");
%% Read M^3 file
disp("Loading M3 file ...");
load(matfile);
wac_image = cell2mat(cellReflRegistration(end));
[h_wac, w_wac] = size(wac_image);

%% Co-Register
disp("Clicking Co-Registration ...");
conversion_factor = 300.0 / 2048.0;
new_h_miniRF = uint16(str2double(cell2mat(sizes(1))) * conversion_factor);
new_w_miniRF = uint16(str2double(cell2mat(sizes(2))) * conversion_factor);
downscaled_miniRF = imresize(miniRF_img, [new_h_miniRF, new_w_miniRF]);
downscaled_miniRF(downscaled_miniRF < -100) = 0.0;
downscaled_miniRF(downscaled_miniRF > 100) = 0.0;

[selected_miniRF_points,selected_wac_points] = cpselect(mat2gray(downscaled_miniRF,[0 0.75]),mat2gray(wac_image,[0 0.1]),'Wait',true);

if sum(size(selected_miniRF_points)) == 0 || sum(size(selected_wac_points)) == 0
    error("User didn't click any control points :( :/ Exiting now ...");
end

%% Compute Homography and transform all miniRF images
disp("Computing transformation matrix and apply it to all images ...");
tform = fitgeotrans(selected_miniRF_points, selected_wac_points, 'projective');
t_matrix = tform.T;

registered_mini_rf_images = {};
for i = 1:length(miniRF_categories)
    % Assuming the miniRF images of each category have same size
    current_file_name = replace(imageFile, "TT", miniRF_categories(i));
    current_path = fullfile(path_miniRF, miniRF_categories(i), current_file_name);
    miniRF_category = multibandread(current_path, sze, "float32", 0, "bsq", "ieee-le");
    downscaled_miniRF_category = imresize(miniRF_category, [new_h_miniRF, new_w_miniRF]);
    registered_mini_rf_images.(cell2mat(miniRF_categories(i))) = imwarp(downscaled_miniRF_category, tform, 'OutputView', imref2d(size(wac_image)));
end

% Finish by saving matlab file
disp("Saving results ...");
save("miniRF_data.mat", "registered_mini_rf_images", "t_matrix", "selected_miniRF_points", "selected_wac_points");
