function extracted_data = readLabel(filepath, keywords)
% read_lbl_file Reads an .lbl file and extracts data based on keywords.
%
%   Inputs:
%       filepath: Path to the .lbl file.
%       keywords: Cell array of keywords to search for.
%
%   Outputs:
%       extracted_data: Cell array containing the extracted data, indexed by keywords.

    fid = fopen(filepath, 'r'); 
    if fid == -1
        error('Could not open the .lbl file.');
    end

    data = textscan(fid, '%s', 'Delimiter', '\n'); 
    fclose(fid);

    data_cell = data{1}; 

    extracted_data = cell(1, length(keywords)); 
    for i = 1:length(keywords)
        extracted_data{i} = ''; 
    end

    for i = 1:length(data_cell)
        line = data_cell{i};
        for j = 1:length(keywords)
            keyword = keywords{j};
            if strncmp(line, keyword, length(keyword))
                subline = strtrim(line(length(keyword)+1:end));
                equal_index = strfind(subline, '='); 
                substring = subline(equal_index+1:end); 
                substring = strtrim(substring); 
                extracted_data{j} = substring;
                break; 
            end
        end
    end

end