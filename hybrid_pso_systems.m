function hybrid_pso_systems()
    clc;
    close all;



    num_particles = 60;
    max_iterations = 150;
    eps_val = 1e-8;

    c1 = 2.0;
    c2 = 2.0;
    k_clamp = 0.25;

    inertia_strategy = 'linear';



    test_systems = {
        struct('name', 'Тестова функція 1', ...
               'tag',  'test_function_1', ...
               'func', @test_function_1, ...
               'dim', 2, ...
               'a', [-5; -5], ...
               'b', [5; 5]),

        struct('name', 'Тестова функція 2', ...
               'tag',  'test_function_2', ...
               'func', @test_function_2, ...
               'dim', 2, ...
               'a', [-5; -5], ...
               'b', [5; 5]),

        struct('name', 'Тестова функція 3', ...
               'tag',  'test_function_3', ...
               'func', @test_function_3, ...
               'dim', 3, ...
               'a', [-5; -5; -5], ...
               'b', [5; 5; 5])
    };



    methods_best = {
        'pso_only',
        'pso_newton_best',
        'pso_broyden_best',
        'pso_gauss_newton_best'
    };

    methods_particles = {
        'pso_newton_particles',
        'pso_broyden_particles',
        'pso_gauss_newton_particles'
    };

    fprintf("\n============================================================\n");
    fprintf("Гібридний метод рою часток для систем нелінійних рівнянь\n");
    fprintf("============================================================\n");

    for s = 1:numel(test_systems)

        system_name = test_systems{s}.name;
        system_func = test_systems{s}.func;
        dim = test_systems{s}.dim;
        a = test_systems{s}.a;
        b = test_systems{s}.b;

        fprintf("\n============================================================\n");
        fprintf("%s\n", system_name);
        fprintf("Розмірність: %d\n", dim);
        fprintf("============================================================\n");

        run_method_group(system_name, system_func, dim, a, b, ...
            num_particles, max_iterations, eps_val, c1, c2, k_clamp, ...
            inertia_strategy, methods_best, ...
            'Група 1: локальне уточнення після PSO');

        run_method_group(system_name, system_func, dim, a, b, ...
            num_particles, max_iterations, eps_val, c1, c2, k_clamp, ...
            inertia_strategy, methods_particles, ...
            'Група 2: уточнення найкращих частинок під час PSO');

        if dim == 2
            plot_residual_surface_2d(system_func, a, b, system_name);

        elseif dim == 3
            plot_residual_slices_3d(system_func, a, b, system_name);
        end
    end
end




function run_method_group(system_name, system_func, dim, a, b, ...
        num_particles, max_iterations, eps_val, c1, c2, k_clamp, ...
        inertia_strategy, methods, group_title)

    fprintf("\n============================================================\n");
    fprintf("%s\n", group_title);
    fprintf("Система: %s\n", system_name);
    fprintf("============================================================\n");

    all_history = cell(1, numel(methods));

    for m = 1:numel(methods)
        method = methods{m};

        fprintf("\n------------------------------------------------------------\n");
        fprintf("Система: %s | Метод: %s\n", system_name, method);
        fprintf("------------------------------------------------------------\n");

        time_start = tic;

        [best_x, best_norm, history, last_iter] = hybrid_pso_system( ...
            system_func, dim, num_particles, max_iterations, ...
            a, b, eps_val, c1, c2, k_clamp, inertia_strategy, method);

        elapsed_time = toc(time_start);

        all_history{m} = history;

        fprintf("\nРезультат для системи: %s | метод: %s\n", system_name, method);
        fprintf("Найкращий знайдений розв'язок x:\n");
        disp(best_x);

        fprintf("Значення F(x):\n");
        disp(system_func(best_x));

        fprintf("||F(x)|| = %.12e\n", best_norm);
        fprintf("Кількість ітерацій = %d\n", last_iter);
        fprintf("Час виконання = %.6f с\n", elapsed_time);
    end

    plot_individual_convergence_results([group_title, ' | ', system_name], methods, all_history);
    plot_convergence_results([group_title, ' | ', system_name], methods, all_history);
end




function [gbest_pos, gbest_value, history, last_iter] = hybrid_pso_system( ...
        F, dim, num_particles, max_iterations, ...
        a, b, eps_val, c1, c2, k_clamp, inertia_strategy, hybrid_method)

    x = zeros(dim, num_particles);
    v = zeros(dim, num_particles);

    for i = 1:num_particles
        x(:, i) = a + rand(dim, 1) .* (b - a);
        v(:, i) = -1 + 2 * rand(dim, 1);
    end

    pbest_pos = x;
    pbest_val = zeros(1, num_particles);

    for i = 1:num_particles
        pbest_val(i) = objective_norm(F, x(:, i));
    end

    [gbest_value, idx] = min(pbest_val);
    gbest_pos = pbest_pos(:, idx);

    history = zeros(1, max_iterations);
    last_iter = max_iterations;

    for iter = 1:max_iterations

        w = getInertiaWeight(inertia_strategy, iter, max_iterations);

        for i = 1:num_particles
            current_val = objective_norm(F, x(:, i));

            if current_val < pbest_val(i)
                pbest_val(i) = current_val;
                pbest_pos(:, i) = x(:, i);
            end

            if pbest_val(i) < gbest_value
                gbest_value = pbest_val(i);
                gbest_pos = pbest_pos(:, i);

                fprintf("Ітерація %d: нове найкраще ||F(x)|| = %.12e\n", iter, gbest_value);
            end
        end


        % Локальне уточнення найкращих частинок під час PSO


        if strcmp(hybrid_method, 'pso_newton_particles') || ...
           strcmp(hybrid_method, 'pso_broyden_particles') || ...
           strcmp(hybrid_method, 'pso_gauss_newton_particles')

            if mod(iter, 10) == 0
                [~, order] = sort(pbest_val);
                count = min(5, num_particles);

                for j = 1:count
                    i = order(j);

                    if strcmp(hybrid_method, 'pso_newton_particles')
                        x_new = newton_method_system(F, x(:, i), 5, 1e-10);

                    elseif strcmp(hybrid_method, 'pso_broyden_particles')
                        x_new = broyden_method_system(F, x(:, i), 5, 1e-10);

                    elseif strcmp(hybrid_method, 'pso_gauss_newton_particles')
                        x_new = gauss_newton_method(F, x(:, i), 5, 1e-10);
                    end

                    x_new = project_bounds(x_new, a, b);
                    val_new = objective_norm(F, x_new);

                    if val_new < pbest_val(i)
                        x(:, i) = x_new;
                        pbest_pos(:, i) = x_new;
                        pbest_val(i) = val_new;

                        if val_new < gbest_value
                            gbest_value = val_new;
                            gbest_pos = x_new;
                        end
                    end
                end
            end
        end

        for i = 1:num_particles
            r1 = rand(dim, 1);
            r2 = rand(dim, 1);

            cognitive = c1 .* r1 .* (pbest_pos(:, i) - x(:, i));
            social = c2 .* r2 .* (gbest_pos - x(:, i));

            v(:, i) = w .* v(:, i) + cognitive + social;
            v(:, i) = clampVelocity(v(:, i), a, b, k_clamp);

            x(:, i) = x(:, i) + v(:, i);
            x(:, i) = project_bounds(x(:, i), a, b);
        end

        history(iter) = max(gbest_value, realmin);

        if gbest_value < eps_val
            fprintf("Досягнуто заданої точності на ітерації %d\n", iter);
            last_iter = iter;
            history = history(1:last_iter);
            return;
        end
    end

    last_iter = max_iterations;


    % Локальне уточнення після завершення PSO


    if strcmp(hybrid_method, 'pso_newton_best')

        x_local = newton_method_system(F, gbest_pos, 50, eps_val);
        x_local = project_bounds(x_local, a, b);
        val_local = objective_norm(F, x_local);

        if val_local < gbest_value
            gbest_pos = x_local;
            gbest_value = val_local;
        end

    elseif strcmp(hybrid_method, 'pso_broyden_best')

        x_local = broyden_method_system(F, gbest_pos, 50, eps_val);
        x_local = project_bounds(x_local, a, b);
        val_local = objective_norm(F, x_local);

        if val_local < gbest_value
            gbest_pos = x_local;
            gbest_value = val_local;
        end

    elseif strcmp(hybrid_method, 'pso_gauss_newton_best')

        x_local = gauss_newton_method(F, gbest_pos, 50, eps_val);
        x_local = project_bounds(x_local, a, b);
        val_local = objective_norm(F, x_local);

        if val_local < gbest_value
            gbest_pos = x_local;
            gbest_value = val_local;
        end
    end

    history(last_iter) = max(gbest_value, realmin);
end



% Функція нев'язки


function val = objective_norm(F, x)
    fx = F(x);
    val = norm(fx, 2);

    if val <= 0
        val = realmin;
    end
end



% Метод Ньютона


function x = newton_method_system(F, x0, max_iter, eps_val)
    x = x0;

    for iter = 1:max_iter
        fx = F(x);

        if norm(fx, 2) < eps_val
            return;
        end

        J = numerical_jacobian(F, x);

        if rcond(J) < 1e-12
            return;
        end

        dx = -J \ fx;

        alpha = 1.0;

        while alpha > 1e-4
            x_trial = x + alpha * dx;

            if norm(F(x_trial), 2) < norm(fx, 2)
                x = x_trial;
                break;
            end

            alpha = alpha / 2;
        end

        if norm(alpha * dx, 2) < eps_val
            return;
        end
    end
end



% Метод Бройдена


function x = broyden_method_system(F, x0, max_iter, eps_val)
    x = x0;
    fx = F(x);

    B = numerical_jacobian(F, x);

    for iter = 1:max_iter
        if norm(fx, 2) < eps_val
            return;
        end

        if rcond(B) < 1e-12
            return;
        end

        s = -B \ fx;

        alpha = 1.0;

        while alpha > 1e-4
            x_new = x + alpha * s;
            fx_new = F(x_new);

            if norm(fx_new, 2) < norm(fx, 2)
                break;
            end

            alpha = alpha / 2;
        end

        x_new = x + alpha * s;
        fx_new = F(x_new);

        y = fx_new - fx;
        s_real = x_new - x;

        if norm(s_real, 2) > 1e-12
            B = B + ((y - B * s_real) * s_real') / (s_real' * s_real);
        end

        x = x_new;
        fx = fx_new;
    end
end



% Метод Гауса-Ньютона


function x = gauss_newton_method(F, x0, max_iter, eps_val)
    x = x0;
    lambda = 1e-6;

    for iter = 1:max_iter
        fx = F(x);

        if norm(fx, 2) < eps_val
            return;
        end

        J = numerical_jacobian(F, x);

        A = J' * J + lambda * eye(length(x));
        b = -J' * fx;

        if rcond(A) < 1e-12
            return;
        end

        dx = A \ b;

        alpha = 1.0;

        while alpha > 1e-4
            x_trial = x + alpha * dx;

            if norm(F(x_trial), 2) < norm(fx, 2)
                x = x_trial;
                break;
            end

            alpha = alpha / 2;
        end

        if norm(alpha * dx, 2) < eps_val
            return;
        end
    end
end



% Чисельна матриця Якобі


function J = numerical_jacobian(F, x)
    fx = F(x);
    n = length(x);
    m = length(fx);

    J = zeros(m, n);
    h = 1e-6;

    for j = 1:n
        x_step = x;
        x_step(j) = x_step(j) + h;

        J(:, j) = (F(x_step) - fx) / h;
    end
end


% Обмеження області пошуку та швидкості


function x = project_bounds(x, a, b)
    x = min(max(x, a), b);
end

function v_new = clampVelocity(v, a, b, k)
    vmax = getVmax(a, b, k);
    v_new = max(min(v, vmax), -vmax);
end

function vmax = getVmax(a, b, k)
    vmax = k .* (b - a);
end



% Інерційна вага


function w = getInertiaWeight(strategy, iter, max_iter)
    switch strategy
        case 'constant'
            w = 0.5;

        case 'random'
            w = 0.5 + rand() / 2;

        case 'linear'
            wmax = 0.9;
            wmin = 0.4;
            w = wmax - ((wmax - wmin) / max_iter) * iter;

        case 'chaotic_desc'
            w0 = 0.9;
            wT = 0.4;
            r = rand();
            z = 4 * r * (1 - r);
            w = (w0 - wT) * (max_iter - iter) / max_iter + wT * z;

        case 'chaotic_rand'
            r1 = rand();
            r2 = rand();
            z = 4 * r2 * (1 - r2);
            w = 0.5 * r1 + 0.5 * z;

        otherwise
            error('Невідома стратегія інерційної ваги');
    end
end





function y = test_function_1(x)
    x1 = x(1);
    x2 = x(2);

    y = [
        x1^2 + x2^2 - 4;
        x1 - x2
    ];
end



function y = test_function_2(x)
    x1 = x(1);
    x2 = x(2);

    y = [
        sin(3*x1) + cos(4*x2) + 0.1*x1 - 0.2;
        cos(5*x1) - sin(3*x2) + 0.1*x2
    ];
end



function y = test_function_3(x)
    x1 = x(1);
    x2 = x(2);
    x3 = x(3);

    y = [
        sin(3*x1) + cos(4*x2) + 0.1*x3 - 0.5;
        cos(5*x2) + sin(3*x3) + 0.1*x1;
        sin(4*x1*x3) + cos(2*x2) - 0.3
    ];
end




function name = translate_method_name(method)
    switch method
        case 'pso_only'
            name = 'Звичайний PSO';

        case 'pso_newton_best'
            name = 'PSO + метод Ньютона';

        case 'pso_broyden_best'
            name = 'PSO + метод Бройдена';

        case 'pso_gauss_newton_best'
            name = 'PSO + метод Гауса-Ньютона';

        case 'pso_newton_particles'
            name = 'PSO + Ньютон для частинок';

        case 'pso_broyden_particles'
            name = 'PSO + Бройден для частинок';

        case 'pso_gauss_newton_particles'
            name = 'PSO + Гаус-Ньютон для частинок';

        otherwise
            name = strrep(method, '_', ' ');
    end
end




function h_safe = make_positive_history(h)
    h_safe = h;
    h_safe(h_safe <= 0) = realmin;
end




function plot_individual_convergence_results(title_text, methods, all_history)
    n_methods = numel(methods);

    figure('Name', title_text, 'Position', [80, 80, 1300, 700]);

    if n_methods == 4
        rows = 2;
        cols = 2;
    elseif n_methods == 3
        rows = 1;
        cols = 3;
    else
        rows = 1;
        cols = n_methods;
    end

    for i = 1:n_methods
        subplot(rows, cols, i);

        h = make_positive_history(all_history{i});
        semilogy(1:length(h), h, 'LineWidth', 2);

        grid on;
        box on;

        xlabel('Номер ітерації', 'FontSize', 13);
        ylabel('||F(x)||', 'FontSize', 13);

        method_name = translate_method_name(methods{i});
        title(method_name, ...
              'Interpreter', 'none', ...
              'FontSize', 13, ...
              'FontWeight', 'bold');

        xlim([1, max(length(h), 2)]);


        set(gca, 'FontSize', 12);
    end
end




function plot_convergence_results(title_text, methods, all_history)
    n_methods = numel(methods);

    clean_names = cell(1, n_methods);
    for i = 1:n_methods
        clean_names{i} = translate_method_name(methods{i});
    end

    figure('Name', title_text, 'Position', [150, 120, 1050, 650]);

    hold on;
    grid on;
    box on;

    max_len = 0;

    for i = 1:n_methods
        h = make_positive_history(all_history{i});
        semilogy(1:length(h), h, 'LineWidth', 2);
        max_len = max(max_len, length(h));
    end

    xlabel('Номер ітерації', 'FontSize', 14);
    ylabel('Найкраще значення ||F(x)||', 'FontSize', 14);

    title(title_text, ...
          'Interpreter', 'none', ...
          'FontSize', 14, ...
          'FontWeight', 'bold');

    legend(clean_names, ...
           'Location', 'eastoutside', ...
           'FontSize', 11);

    xlim([1, max(max_len, 2)]);


    set(gca, 'FontSize', 12);

    hold off;
end




function plot_residual_surface_2d(F, a, b, system_name)

    n_grid = 45;

    x1_vals = linspace(a(1), b(1), n_grid);
    x2_vals = linspace(a(2), b(2), n_grid);

    [X1, X2] = meshgrid(x1_vals, x2_vals);
    Z = zeros(size(X1));

    for i = 1:n_grid
        for j = 1:n_grid
            point = [X1(i, j); X2(i, j)];
            Z(i, j) = norm(F(point), 2);
        end
    end

    Zlog = log10(Z + 1e-12);

    figure('Name', ['Поверхня нев''язки: ', system_name], ...
           'Position', [200, 120, 900, 650]);

    surf(X1, X2, Zlog, ...
        'EdgeColor', 'none', ...
        'FaceAlpha', 0.92);

    colormap(jet);
    colorbar;
    grid on;
    box on;
    shading interp;

    xlabel('x_1', 'FontSize', 14);
    ylabel('x_2', 'FontSize', 14);
    zlabel('log_{10}(||F(x)||)', 'FontSize', 14);

    title(['Поверхня функції нев''язки: ', system_name], ...
          'Interpreter', 'none', ...
          'FontSize', 14, ...
          'FontWeight', 'bold');


    set(gca, 'FontSize', 12);

    cb = colorbar;
    set(cb, 'FontSize', 12);

    view(45, 30);
    camlight headlight;
    lighting gouraud;
end




function plot_residual_slices_3d(F, a, b, system_name)

    n_grid = 30;

    x1_vals = linspace(a(1), b(1), n_grid);
    x2_vals = linspace(a(2), b(2), n_grid);

    [X1, X2] = meshgrid(x1_vals, x2_vals);

    x3_slices = [0];

    for s = 1:length(x3_slices)

        x3_fixed = x3_slices(s);
        Z = zeros(size(X1));

        for i = 1:n_grid
            for j = 1:n_grid
                point = [X1(i, j); X2(i, j); x3_fixed];
                Z(i, j) = norm(F(point), 2);
            end
        end

        Zlog = log10(Z + 1e-12);

        figure('Name', ['Зріз нев''язки: ', system_name], ...
               'Position', [220, 140, 900, 650]);

        surf(X1, X2, Zlog, ...
            'EdgeColor', 'none', ...
            'FaceAlpha', 0.92);

        colormap(jet);
        colorbar;
        grid on;
        box on;
        shading interp;

        xlabel('x_1', 'FontSize', 14);
        ylabel('x_2', 'FontSize', 14);
        zlabel('log_{10}(||F(x)||)', 'FontSize', 14);

        title(['Зріз функції нев''язки: ', system_name, ...
               ', x_3 = ', num2str(x3_fixed)], ...
              'Interpreter', 'none', ...
              'FontSize', 14, ...
              'FontWeight', 'bold');


        set(gca, 'FontSize', 12);

        cb = colorbar;
        set(cb, 'FontSize', 12);

        view(45, 30);
        camlight headlight;
        lighting gouraud;
    end
end
