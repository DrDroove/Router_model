from sys import modules

import numpy as np
import matplotlib.pyplot as plt
import os
import pickle
import plotly.graph_objects as go
import pandas as pd
import pymannkendall as mk
import psutil
import sympy as sp

from functools import partial
from concurrent.futures import ProcessPoolExecutor
from statsmodels.tsa.stattools import acf
from mpl_toolkits.mplot3d import Axes3D
from statistics import mean
from itertools import chain

from system import *
from events import *
from regressions import *
from RBF_regression import *
from Gaussian_Process_Regression import *


#print(simulation.snapshots)
def draw_all_graphs(snapshots, lambdas, postfix=""):
    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)

    times = [snap[0] for snap in snapshots]
    mean_durations = [snap[2] for snap in snapshots]
    queues_lengths = [snap[3] for snap in snapshots]
    mean_queue_lenghs = [snap[4] for snap in snapshots]
    mean_wait_times = [snap[5] for snap in snapshots]

    plt.figure()
    for thread_idx in range(NUMBER_OF_THREADS):
        mean_state_durations = [d[thread_idx] for d in mean_durations]
        plt.plot(times, mean_state_durations, marker='.', linestyle='-', label=f"Thread {thread_idx+1}", gid=f"Thread_{thread_idx+1}")
    plt.xlabel("Time")
    plt.ylabel("Mean State Duration")
    plt.title("Time vs Mean State Duration")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"time_mean_duration{postfix}.png"), dpi=200)
    plt.close()


    plt.figure(figsize=(30, 8))
    for thread_idx in range(NUMBER_OF_THREADS):
        thread_lengths = [q[thread_idx] for q in queues_lengths]

        plt.plot(times, thread_lengths, marker='.', linestyle='-', label=f"Thread {thread_idx+1}, Lambda = {lambdas[thread_idx]}", gid=f"Thread_{thread_idx+1}")
    plt.xlabel("Time")
    plt.ylabel("Queue Length")
    plt.title(f"Time vs Queue Length per Thread. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"time_queue_per_thread{postfix}.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(30, 8))
    for thread_idx in range(NUMBER_OF_THREADS):
        mean_lengths = [mq[thread_idx] for mq in mean_queue_lenghs]

        plt.plot(times, mean_lengths, marker='.', linestyle='-', label=f"Thread {thread_idx+1}, Lambda = {lambdas[thread_idx]}", gid=f"Thread_{thread_idx+1}")
    plt.xlabel("Time")
    plt.ylabel("Mean Queue Length")
    plt.title(f"Time vs Mean Queue Length per Thread. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"mean_queue_length_by_thread{postfix}.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(30, 8))
    for thread_idx in range(NUMBER_OF_THREADS):
        mean_wait_times_by_thread = [mt[thread_idx] for mt in mean_wait_times]

        plt.plot(times, mean_wait_times_by_thread, marker='.', linestyle='-', label=f"Thread {thread_idx+1}, Lambda = {lambdas[thread_idx]}", gid=f"Thread_{thread_idx+1}")
    plt.xlabel("Time")
    plt.ylabel("Mean Wait Times")
    plt.title(f"Time vs Mean Wait Times per Thread. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"mean_wait_times_by_thread{postfix}.png"), dpi=200)
    plt.close()

def check_if_stationary(mean_queues_lengths, mean_wait_times, mean_state_durations, number_of_steps, tolerancy_lengths, tolerancy_wait_times, tolerancy_state_durations):
    step = len(mean_queues_lengths)//number_of_steps
    thread_is_stationary = [False]*len(mean_queue_lenghs[0])
    for t1 in range(0, len(mean_queues_lengths)-step, step):
        t2 = t1 + step//4
        t3 = t1 + step//2
        t4 = t1 + 3*step//4
        for i in range(0,len(mean_queue_lenghs[0])):
            delta_lengths = max(mean_queues_lengths[t1][i], mean_queues_lengths[t2][i], mean_queues_lengths[t3][i], mean_queues_lengths[t4][i]) - min(mean_queues_lengths[t1][i], mean_queues_lengths[t2][i], mean_queues_lengths[t3][i], mean_queues_lengths[t4][i])
            delta_wait_times = max(mean_wait_times[t1][i], mean_wait_times[t2][i], mean_wait_times[t3][i], mean_wait_times[t4][i]) - min(mean_wait_times[t1][i], mean_wait_times[t2][i], mean_wait_times[t3][i], mean_wait_times[t4][i])
            delta_state_duration = max(mean_state_durations[t1][i], mean_state_durations[t2][i], mean_state_durations[t3][i], mean_state_durations[t4][i]) - min(mean_state_durations[t1][i], mean_state_durations[t2][i], mean_state_durations[t3][i], mean_state_durations[t4][i])
            if delta_lengths<tolerancy_lengths and delta_state_duration<tolerancy_state_durations and delta_wait_times<tolerancy_wait_times:
                thread_is_stationary[i]=True
            else:
                thread_is_stationary[i]=False
        if all(thread_is_stationary):
            return(True,t1)
    return (False, None)

def check_if_stationary_v2(
    mean_queue_lengths,
    mean_wait_times,
    mean_state_durations,
    number_of_windows,
    tolerance_lengths,
    tolerance_wait_times,
    tolerance_state_durations,
):
    step = len(mean_queue_lengths) // number_of_windows
    num_threads = len(mean_queue_lengths[0])

    def is_within_tolerance(values, tolerance):
        if mean(values)>0:
            return (max(values) - min(values))/mean(values) < tolerance
        else:
            return False

    for t1 in range(0, len(mean_queue_lengths) - step, step):
        times = [
            t1,
            t1 + step // 4,
            t1 + step // 2,
            t1 + 3 * step // 4,
        ]

        for thread in range(num_threads):
            stationary = all([
                is_within_tolerance(
                    [mean_queue_lengths[t][thread] for t in times],
                    tolerance_lengths,
                ),
                is_within_tolerance(
                    [mean_wait_times[t][thread] for t in times],
                    tolerance_wait_times,
                ),
                is_within_tolerance(
                    [mean_state_durations[t][thread] for t in times],
                    tolerance_state_durations,
                ),
            ])

            if not stationary:
                break
        else:
            return True, t1

    return False, None

def check_if_stationary_with_phanthom_sim(mean_queues_lengths, mean_phanthom_queues_length, tol):
    i = 0
    for mt, mt_with_initial_queues in zip(mean_queues_lengths, mean_phanthom_queues_length):
        for thread in range(NUMBER_OF_THREADS):
            if not( i>10 and abs(mt[thread] - mt_with_initial_queues[thread])/mean([mt_with_initial_queues[thread], mt[thread]]) < tol):
                break
        else:
            return True, i
        i += 1

    return False, None

def check_if_stationary_with_phanthom_sim_v2(
    mean_queues_lengths,
    mean_phantom_queues_length,
    tol,
    window_size=50,
    min_steps=10
):
    num_steps = len(mean_queues_lengths)

    if num_steps < min_steps + window_size:
        return False, None

    for i in range(min_steps + window_size, num_steps):
        # Calculate moving average over the last `window_size` steps
        window_orig = mean_queues_lengths[i - window_size : i]
        window_phan = mean_phantom_queues_length[i - window_size : i]

        all_threads_converged = True

        for thread in range(NUMBER_OF_THREADS):
            avg_orig = np.mean([step[thread] for step in window_orig])
            avg_phan = np.mean([step[thread] for step in window_phan])

            denom = (avg_orig + avg_phan) / 2.0


            if denom == 0:
                continue

            rel_diff = abs(avg_orig - avg_phan) / denom

            if rel_diff >= tol:
                all_threads_converged = False
                break

        if all_threads_converged:
            return True, i

    return False, None

def check_if_stationary_with_hamed_rao_test(
    mean_queues_lengths,
    window_size=1000,
    min_warmup=0,
    step_size=1000,
    alpha=0.01
):
    start_index = min_warmup + window_size
    if start_index> len(mean_queues_lengths):
        print("Too small")
        return False,None

    thread_length = []
    for thread_idx in range(NUMBER_OF_THREADS):
        thread_length.append([q[thread_idx] for q in mean_queues_lengths])
    thread_length = np.asarray(thread_length)

    for current_idx in range(start_index, len(mean_queues_lengths), step_size):
        for thread_idx in range(NUMBER_OF_THREADS):

            window_data = thread_length[thread_idx][current_idx - window_size : current_idx]
            if np.all(window_data==window_data[0]):
                continue
            try:
                result = mk.hamed_rao_modification_test(window_data, alpha)
                if result.p < alpha:
                    break
            except Exception as e:
                print(e)
                break
        else:
            return True, current_idx
    return False, None

def is_stationary(queues_lengths, lag, threshold):
    is_stationary = []
    for thread_idx in range(NUMBER_OF_THREADS):
        thread_lengths = [q[thread_idx] for q in queues_lengths]
        acf_values = acf(thread_lengths, nlags=lag)
        is_stationary.append(acf_values[-1]<threshold)
    return any(is_stationary)

def is_stationary_v2(mean_queues_lengths, threshold=0.1):
    length = len(mean_queues_lengths)
    rel_dif = [np.abs(mqlh-mqle)/mqle for mqlh, mqle in zip(mean_queues_lengths[length*3//4], mean_queues_lengths[-1])]

    if np.max(rel_dif) < threshold:
        return True
    else:
        return False

def generate_lambda_mesh(minLambda, maxLambda, step):
    lambdas = []
    for l1 in np.arange(1, maxLambda, step):
        for l2 in np.arange(1, maxLambda, step):
            for l3 in np.arange(1, maxLambda, step):
                lambdas.append((l1,l2,l3))
    return lambdas

def generate_lambda_mesh_2d(minLambda, maxLambda, step):
    lambdas = [[]]
    i = 0
    for l1 in np.arange(minLambda, maxLambda, step):
        for l2 in np.arange(minLambda, maxLambda, step):
            lambdas[i].append((l1,l2))
        i+=1
        lambdas.append([])
    return lambdas[:-1]

def generate_lambda_mesh_govno(step):
    lambdas = []
    for l1 in np.arange(0+step, 5, step):
        for l2 in np.arange(65+step, 75, step):
            for l3 in np.arange(0+step, 5, step):
                lambdas.append((l1,l2,l3))
    return lambdas

def generate_epsilon_mesh(Eps_max, step):
    epsilons = []
    for e1 in np.arange(0, Eps_max, step):
        for e2 in np.arange(0, Eps_max, step):
            for e3 in np.arange(0, Eps_max, step):
                epsilons.append((e1,e2,e3))
    return epsilons

def generate_epsillon_gradient_mesh(Eps_max):
    epsilons = []
    step = Eps_max//2.0
    for e1 in np.arange(0, Eps_max, step):
        for e2 in np.arange(0, Eps_max, step):
            for e3 in np.arange(0, Eps_max, step):
                epsilons.append((e1,e2,e3))
    return epsilons

def generate_TMax_mesh(maxTMax, step):
    TMaxes = []
    for t in np.arange(step, maxTMax, step):
        TMaxes.append(t)
    return TMaxes

def generate_TMax_gradient_mesh(maxTMax):
    TMaxes = []
    step = maxTMax//4
    for t in np.arange(1, maxTMax, step):
        TMaxes.append(t)
    return TMaxes

def run_simulation_for_stationary_mode(epsilons, TMax, lambdas):
    simulation = System(epsilons, TMax)

    t = np.zeros(NUMBER_OF_THREADS)
    while True: #Income generation
        array_tau = np.random.uniform(size=NUMBER_OF_THREADS)
        array_tau = -np.log(array_tau)/lambdas
        t += array_tau
        if np.all(t > T_END):
            break
        for i in range(NUMBER_OF_THREADS):
            if t[i]<= T_END:
                random_size = np.random.uniform()
                if random_size < PROBABILITY_OF_SMALL_GROUP:
                    simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
                else:
                    simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))


    simulation.run()
    #draw_all_graphs(simulation.snapshots, lambdas)

    mean_queues_lengths = [snap[4] for snap in simulation.snapshots]

    # tail = int(len(queues_lengths)*0.5)

    return (is_stationary_v2(mean_queues_lengths), lambdas)

def run_simulation_for_stationary_mode_v2(epsilons, TMax, lambdas, sample_size):
    results = []
    for i in range(sample_size):
        simulation = System(epsilons, TMax)

        t = np.zeros(NUMBER_OF_THREADS)
        while True: #Income generation
            array_tau = np.random.uniform(size=NUMBER_OF_THREADS)
            array_tau = -np.log(array_tau)/lambdas
            t += array_tau
            if np.all(t > T_END):
                break
            for i in range(NUMBER_OF_THREADS):
                if t[i]<= T_END:
                    random_size = np.random.uniform()
                    if random_size < PROBABILITY_OF_SMALL_GROUP:
                        simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
                    else:
                        simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))


        simulation.run()

        mean_queues_lengths = [snap[4] for snap in simulation.snapshots]
        mean_wait_times = [snap[5] for snap in simulation.snapshots]
        mean_state_duration = [snap[2] for snap in simulation.snapshots]

        results.append(check_if_stationary_with_hamed_rao_test(mean_queues_lengths)[0] and check_if_stationary_v2(mean_queues_lengths, mean_wait_times, mean_state_duration, 25,0.01,0.01,0.01)[0])


    return (mean(results)>=0.5, lambdas, sum(results))

def run_simulation_for_stationary_mode_in_slice_smart(epsilons, TMax, sample_size, lambdas_slice):
    n = len(lambdas_slice)

    if n == 0:
        raise ValueError("Lambda grid cannot be empty")

    # Cache results so we never simulate the same point twice.
    results = {}

    def check(index):
        if index not in results:
            results[index] = safe_run_simulation_for_stationary_mode_v2(epsilons, TMax, sample_size, lambdas_slice[index])
        return results[index][0]

    # Check the first point.
    if not check(0):
        return 0, results

    # Exponential search
    low = 0
    step = 1

    while low + step < n:
        index = low + step

        if check(index):
            low = index
            step *= 2
        else:
            high = index
            break
    else:
        # Every point checked so far was stationary.
        # Check the final grid point if it hasn't been checked.
        if low == n - 1:
            return low, results

        if check(n - 1):
            return n - 1, results

        high = n - 1

    # Binary search
    while high - low > 1:
        mid = (low + high) // 2

        if check(mid):
            low = mid
        else:
            high = mid

    return low, results

def run_simulation_for_epsilon_optimisation(lambdas, TMax, epsilons):
    simulation = System(epsilons, TMax)

    t = np.zeros(NUMBER_OF_THREADS)
    while True: #Income generation
        array_tau = np.random.uniform(size=NUMBER_OF_THREADS)
        array_tau = -np.log(array_tau)/lambdas
        t += array_tau
        if np.all(t > T_END):
            break
        for i in range(NUMBER_OF_THREADS):
            if t[i]<= T_END:
                random_size = np.random.uniform()
                if random_size < PROBABILITY_OF_SMALL_GROUP:
                    simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
                else:
                    simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))


    simulation.run()

    mean_wait_times_by_threads_last = simulation.snapshots[-1][5]
    number_of_served_calls = simulation.number_of_served_calls

    if sum(number_of_served_calls) == 0:
        print(TMax, epsilons)
        return

    sum_mean_wait_times = sum(mwt*sc for mwt, sc in zip(mean_wait_times_by_threads_last, number_of_served_calls))

    mean_wait_time = sum_mean_wait_times/(sum(number_of_served_calls))


    return (mean_wait_time, simulation.kll.get_quantile(0.99), mean_wait_times_by_threads_last, epsilons)

def run_simulation_for_TMax_optimaztion(lambdas, epsilons, TMax):
    print(f'running TMax plane-old-opt for TMax:{TMax}')

    simulation = System(epsilons, TMax)

    t = np.zeros(NUMBER_OF_THREADS)
    while True: #Income generation
        array_tau = np.random.uniform(size=NUMBER_OF_THREADS)
        array_tau = -np.log(array_tau)/lambdas
        t += array_tau
        if np.all(t > T_END):
            break
        for i in range(NUMBER_OF_THREADS):
            if t[i]<= T_END:
                random_size = np.random.uniform()
                if random_size < PROBABILITY_OF_SMALL_GROUP:
                    simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
                else:
                    simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))


    simulation.run()

    mean_wait_times_by_threads_last = simulation.snapshots[-1][5]
    number_of_served_calls = simulation.number_of_served_calls

    sum_mean_wait_times = sum(mwt*sc for mwt, sc in zip(mean_wait_times_by_threads_last, number_of_served_calls))

    mean_wait_time = sum_mean_wait_times/(sum(number_of_served_calls))

    return (mean_wait_time, simulation.kll.get_quantile(0.99), mean_wait_times_by_threads_last, TMax)

def safe_run_simulation_for_TMax_optimaztion(lambdas, epsilons, TMax):
    try:
        return run_simulation_for_TMax_optimaztion(lambdas, epsilons, TMax)
    except RuntimeError:
        return (None, TMax)

def safe_run_simulation_for_Epsillon_optimaztion(lambdas, TMax, epsilons):
    try:
        return run_simulation_for_epsilon_optimisation(lambdas, TMax, epsilons)
    except RuntimeError:
        return (None, epsilons)

def safe_run_simulation_for_stationary_mode(epsilons, TMax, lambdas):
    try:
        return run_simulation_for_stationary_mode(epsilons, TMax, lambdas)
    except RuntimeError:
        return (True, lambdas)

def safe_run_simulation_for_stationary_mode_v2(epsilons, TMax, sample_size, lambdas):
    try:
        return run_simulation_for_stationary_mode_v2(epsilons, TMax, lambdas, sample_size)
    except RuntimeError:
        return (False, lambdas, 0)

def gradient_TMax_optimization(lambdas, epsillons, stepVariants, weight_for_CVaR_99, startPoint):
    print(f'running TMax grad-opt for TMax:{startPoint}')
    curr_point = startPoint
    curr_optimization_metric = 10**8

    test_variant = partial(safe_run_simulation_for_TMax_optimaztion, lambdas, epsillons)

    tested_vars = []

    for step in stepVariants:
        last_point = curr_point+1
        iter = 0
        while last_point!=curr_point and curr_point>0 and curr_point<150 and iter<10000:
            iter+=1
            last_point = curr_point
            potential_variants = []
            if not(curr_point+step in tested_vars):
                potential_variants.append(test_variant(curr_point+step))
                tested_vars.append(curr_point+step)
            if not(max(curr_point-step,0) in tested_vars):
                potential_variants.append(test_variant(max(curr_point-step,0)))
                tested_vars.append(max(curr_point-step,0))

            for var in potential_variants:
                if (var[0] != None) and var[0] + weight_for_CVaR_99*var[1]<curr_optimization_metric:
                    curr_optimization_metric = var[0] + weight_for_CVaR_99*var[1]
                    curr_point = var[3]

    return (curr_optimization_metric, curr_point)

def gradient_epsillon_optimization(lambdas, TMax, stepVariants, weight_for_CVaR_99, startPoint):
    print(f'running Epsillon grad-opt for Epsillons:{startPoint}')
    curr_point = startPoint
    curr_optimization_metric = 10**8

    test_variant = partial(safe_run_simulation_for_Epsillon_optimaztion, lambdas, TMax)

    tested_vars=[]

    for step in stepVariants:
        last_point = (10000, 1000000, 100000)
        iter = 0
        while last_point!=curr_point and iter<10000:
            iter+=1
            last_point = curr_point
            step_matrix = np.eye(len(curr_point))*step
            next_points = np.vstack([curr_point+step_matrix, curr_point-step_matrix])
            next_points_tuples = [tuple(p) for p in next_points]
            next_points_tuples = filter(lambda p: all(el>=0 and el<=10*TMax and not(el in tested_vars) for el in p), next_points_tuples)
            potential_variants = map(test_variant, next_points_tuples)
            for var in potential_variants:
                if (var[0] != None) and var[0]+weight_for_CVaR_99*var[1]<curr_optimization_metric:
                    curr_optimization_metric = var[0]+weight_for_CVaR_99*var[1]
                    curr_point = var[3]
                    #print(curr_point)


    return (curr_optimization_metric, curr_point)

def draw_lambdas_vs_overload(name):
    with open(name+'.pkl', 'rb') as f:
        results = pickle.load(f)

    df = pd.DataFrame({
        'x': [item[1][0] for item in results],
        'y': [item[1][1] for item in results],
        'z': [item[1][2] for item in results],
        'is_stationary': [item[0] for  item in results]
    })

    _GREEN = 'rgba(0,128,0,1.0)'
    _RED = 'rgba(255,0,0,0)'

    df['color_rgba'] = np.where(df['is_stationary'], _GREEN, _RED)
    df['text'] = np.where(df['is_stationary'], 'Not overloaded', 'Overloaded')


    fig = go.Figure(data=[go.Scatter3d(
        x=df['x'],
        y=df['y'],
        z=df['z'],
        mode='markers',
        marker=dict(
            size=3,
            color=df['color_rgba'],
            # opacity=df['opacity'],
            line=dict(width=0)
        ),
        text=df['text'],
        hoverinfo='text'
    )])

    fig.update_layout(
        title='Lambdas vs Overload',
        scene=dict(
            xaxis_title='Lambda 1',
            yaxis_title='Lambda 2',
            zaxis_title='Lambda 3',
        ),
        margin=dict(l=0, r=0, b=0,  t=40)
    )

    html_filename = 'interactive_3_'+name+'.html'
    fig.write_html(html_filename)

def anylize_epsilon_optimization(filename):
    with open(filename, 'rb') as f:
        results = pickle.load(f)

    general_mean_wait_times = [r[0] for r in results]
    min_general_wait_time = min(general_mean_wait_times)
    index_of_min_general_wait_time = general_mean_wait_times.index(min_general_wait_time)

    print(f"All threads general optimal:\nGeneral Mean wait time: {results[index_of_min_general_wait_time][0]},\nMean wait times by threads:{results[index_of_min_general_wait_time][1]},\nEpsilons:{results[index_of_min_general_wait_time][2]}\n")

    mean_wait_times_by_threads = [r[1] for r in results]
    for thread_idx in range(NUMBER_OF_THREADS):
        mean_wait_times = [mt[thread_idx] for mt in mean_wait_times_by_threads]

        min_wait_time = min(mean_wait_times)
        index_of_min_wait_time = mean_wait_times.index(min_wait_time)

        print(f"Thread {thread_idx} marginal optimal:\nGeneral mean wait time:{results[index_of_min_wait_time][0]}\nMin wait time by threads: {results[index_of_min_wait_time][1]},\nEpsilons:{results[index_of_min_wait_time][2]}\n")

    return results[index_of_min_general_wait_time][2]#actual optimal epsilons for general

def anylize_TMax_optimization(filename):
    with open(filename, 'rb') as f:
        results = pickle.load(f)

    general_mean_wait_times = [r[0] for r in results]

    min_val = 10**8
    min_TMax = 10**8
    index_of_min_general_wait_time = 0
    for i in range(len(general_mean_wait_times)):
        if results[i][0]<min_val:
            min_val = results[i][0]
            min_TMax = results[i][2]
            index_of_min_general_wait_time  =  i
        elif results[i][0] ==  min_val  and results[i][2]<min_TMax:
            min_val = results[i][0]
            min_TMax = results[i][2]
            index_of_min_general_wait_time  =  i

    print(f"All threads general optimal:\nGeneral Mean wait time: {results[index_of_min_general_wait_time][0]},\nMean wait times by threads:{results[index_of_min_general_wait_time][1]},\nT_max:{results[index_of_min_general_wait_time][2]}\n")

    mean_wait_times_by_threads = [r[1] for r in results]
    for thread_idx in range(NUMBER_OF_THREADS):
        mean_wait_times = [mt[thread_idx] for mt in mean_wait_times_by_threads]

        min_wait_time = min(mean_wait_times)
        index_of_min_wait_time = mean_wait_times.index(min_wait_time)

        print(f"Thread {thread_idx} marginal optimal:\nGeneral mean wait time:{results[index_of_min_wait_time][0]}\nMin wait time by threads: {results[index_of_min_wait_time][1]},\nT_max:{results[index_of_min_wait_time][2]}\n")
    return results[index_of_min_general_wait_time][2]#actual opimal TMax for general

def anylize_gradient_TMax_optimization(filename):
    with open(filename, 'rb') as f:
        results = pickle.load(f)

    general_mean_wait_times = [r[0] for r in results]

    min_val = 10**8
    min_TMax = 10**8
    index_of_min_general_wait_time = 0
    for i in range(len(general_mean_wait_times)):
        if results[i][0]<min_val:
            min_val = results[i][0]
            min_TMax = results[i][1]
            index_of_min_general_wait_time  =  i
        elif results[i][0] ==  min_val  and results[i][1]<min_TMax:
            min_val = results[i][0]
            min_TMax = results[i][1]
            index_of_min_general_wait_time  =  i

    return results[index_of_min_general_wait_time][1], results[index_of_min_general_wait_time][0] #actual opimal TMax for general

def anylize_gradient_epsillons_optimization(filename):
    with open(filename, 'rb') as f:
        results = pickle.load(f)

    general_mean_wait_times = [r[0] for r in results]
    min_general_wait_time = min(general_mean_wait_times)
    index_of_min_general_wait_time = general_mean_wait_times.index(min_general_wait_time)
    #print(results[index_of_min_general_wait_time])
    return results[index_of_min_general_wait_time][1], results[index_of_min_general_wait_time][0]


def rotate_points(points: list[tuple[bool, tuple[float, float], int]]) -> list[tuple[bool, tuple[float, float], int]]:
    from math import sqrt
    return [
        (verdict, ((x - y) / sqrt(2), (x + y) / sqrt(2)), certainty)
        for verdict, (x, y), certainty in points
    ]

def filter_unsymmetrical_in_rotated_coords(
        points: list[tuple[bool, tuple[float, float], int]],
        tol : float = 1e-6,
) -> list[tuple[bool, tuple[float, float], int]]:
    from math import isclose
    indexed = list(enumerate(points))
    return [
        (verdict, (x, y), certainty)
        for i, (verdict, (x, y), certainty) in indexed
        if any(
            i != j
            and isclose(ox, -x, abs_tol=tol)
            and isclose(oy, y, abs_tol=tol)
            and verdict == o_verdict
            for j,( o_verdict, (ox, oy), _ )in indexed
        )
    ]

def get_boundary_points(results):
    from collections import defaultdict

    slices = defaultdict(list)

    for verdict, (x, y), certainty in results:
        slices[x].append((y, verdict, certainty))

    boundary_points = []

    for x, points in slices.items():

        points.sort(key=lambda p: p[0])

        positive_points = [
            p for p in points if p[1]
        ]

        if not positive_points:
            continue

        # Highest stationary point
        last_positive = max(
            positive_points,
            key=lambda p: p[0]
        )

        y_positive = last_positive[0]

        # Find nearest non-stationary point ABOVE it
        negative_points = [
            p for p in points
            if not p[1] and p[0] > y_positive
        ]

        if not negative_points:
            continue

        first_negative = min(
            negative_points,
            key=lambda p: p[0]
        )

        y_negative = first_negative[0]

        # Midpoint of the transition interval
        y_boundary = (y_positive + y_negative) / 2

        certainty = min(
            last_positive[2],
            first_negative[2]
        )

        boundary_points.append(
            (True, (x, y_boundary), certainty)
        )

    return boundary_points




def main():

    # ARRAY_OF_LAMBDAS = generate_lambda_mesh(4, 0.1)
    # results = []

    # with ProcessPoolExecutor(max_workers=15) as executor:
    #     for res in executor.map(run_simulation, ARRAY_OF_LAMBDAS):
    #         results.append(res)
    # with open('lambdas_vs_overload.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # ARRAY_OF_EPSILONS = generate_epsilon_mesh(T_MAX*10, 1)
    # results = []

    # run_with_configured_lambdas = partial(run_simulation_for_epsilon_optimisation, (3,5,1))

    # with ProcessPoolExecutor(max_workers=12) as executor:
    #     for res in executor.map(run_with_configured_lambdas, ARRAY_OF_EPSILONS):
    #         results.append(res)
    # with open('epsilons_vs_mean_times.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # ARRAY_OF_Tmaxes = generate_TMax_mesh(100, 0.1)
    # results = []

    # run_with_configured_lambdas_and_eps = partial(run_simulation_for_TMax_optimaztion, (1.5,2,1), (5,5,5))

    # with ProcessPoolExecutor(max_workers=12) as executor:
    #     for res in executor.map(run_with_configured_lambdas_and_eps, ARRAY_OF_Tmaxes):
    #         results.append(res)
    # with open('Tmaxes_vs_mean_times.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # TMax = anylize_TMax_optimization('Tmaxes_vs_mean_times.pkl')

    # ARRAY_OF_EPSILONS = generate_epsilon_mesh(TMax*10, 1)
    # results = []

    # run_with_configured_lambda_and_TMax = partial(run_simulation_for_epsilon_optimisation, (1.5,2,1), TMax)

    # with ProcessPoolExecutor(max_workers=12) as executor:
    #     for res in executor.map(run_with_configured_lambda_and_TMax, ARRAY_OF_EPSILONS):
    #         results.append(res)
    # with open('epsilons_vs_mean_times.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # epsilons = anylize_epsilon_optimization('epsilons_vs_mean_times.pkl')

    # print("Repeated TMax optimazation:")

    # ARRAY_OF_Tmaxes = [30.0, 40.0, 80.0, 100.0]
    # results = []

    # run_with_configured_lambdas_and_eps = partial(safe_run_simulation_for_TMax_optimaztion, (2,70,1), tuple([5]*3))

    # with ProcessPoolExecutor(max_workers=6) as executor:
    #     for res in executor.map(run_with_configured_lambdas_and_eps, ARRAY_OF_Tmaxes):
    #         results.append(res)
    # with open('Tmaxes_vs_mean_times_many_threads.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # for res in results:
    #     print(f'{res}\n')

    # print("------------TMaxes_MT_done")

    # NUMBER_OF_THREADS = 15

    # ARRAY_OF_Tmaxes = generate_TMax_mesh(30.0, 1)
    # results = []

    # run_with_configured_lambdas_and_eps = partial(safe_run_simulation_for_TMax_optimaztion, tuple([5]*15), tuple([5]*15))

    # with ProcessPoolExecutor(max_workers=6) as executor:
    #     for res in executor.map(run_with_configured_lambdas_and_eps, ARRAY_OF_Tmaxes):
    #         results.append(res)
    # with open('Tmaxes_vs_mean_times_many_threads.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # for res in results:
    #     print(f'{res}\n')

    # print("------------TMaxes_MT_done")

    # lambdas = tuple([5]*15)
    # epsillons = tuple([5]*15)

    # last_epsillons = tuple([4]*15)
    # last_Tmax = 1
    # TMax = 3.6
    # mean_wait_time = 10**8

    # while epsillons!=last_epsillons or not ((TMax>last_Tmax-1e-3) and (TMax< last_Tmax+1e-3)):
    #     # last_Tmax = TMax
    #     # last_epsillons = epsillons
    #     # ARRAY_OF_TMAXES = generate_TMax_gradient_mesh(8)

    #     # results = []

    #     # run_gradient_Tmax_optimization = partial(gradient_TMax_optimization, lambdas, epsillons, [0.5, 0.2, 0,1], 1)

    #     # with ProcessPoolExecutor(max_workers=4) as executor:
    #     #     for res in executor.map(run_gradient_Tmax_optimization, ARRAY_OF_TMAXES):
    #     #         results.append(res)
    #     # with open('Tmaxes_vs_mean_times_gradient_MY.pkl', 'wb') as f:
    #     #     pickle.dump(results, f)
    #     # TMax, mean_wait_time = anylize_gradient_TMax_optimization('Tmaxes_vs_mean_times_gradient_MY.pkl')

    #     ARRAY_OF_EPSILLONS = [tuple([5]*15)]


    #     #print(results)
    #     results = []

    #     run_gradient_epsillon_optimization = partial(gradient_epsillon_optimization, lambdas, TMax, [3.0, 2.0, 1.0], 1)

    #     with ProcessPoolExecutor(max_workers=4) as executor:
    #         for res in executor.map(run_gradient_epsillon_optimization, ARRAY_OF_EPSILLONS):
    #             results.append(res)
    #     with open('Epsillons_vs_mean_times_gradient_MT.pkl', 'wb') as f:
    #         pickle.dump(results, f)
    #     epsillons, mean_wait_time = anylize_gradient_epsillons_optimization('Epsillons_vs_mean_times_gradient_MT.pkl')
    #     #print(epsillons, mean_wait_time)

    #     print(f'Results\nMean wait time: {mean_wait_time}\nTmax: {TMax}\nEpsillons: {epsillons}')
    #     print(results)

    # print(f'Results\nMean wait time: {mean_wait_time}\nTmax: {last_Tmax}\nEpsillons: {last_epsillons}')

    # print('-------------Optimization MT done')
    # NUMBER_OF_THREADS = 3

    # TMax = anylize_TMax_optimization('Tmaxes_vs_mean_times_repeated_opt_TMAx_2.pkl')
    # print('-'*50)
    # TMax = anylize_TMax_optimization('Tmaxes_vs_mean_times.pkl')
    # print('-'*50)
    # anylize_TMax_optimization('Tmaxes_vs_mean_times_repeated_18.pkl')
    # print('-'*50)
    # anylize_TMax_optimization('Tmaxes_vs_mean_times_repeated_55.pkl')

    # lambdas = (2,70,1)
    # epsillons = (5,5,5)

    # last_epsillons = (1,1,1)
    # last_Tmax = 1
    # TMax = 10**8

    # mean_wait_time = 10**8

    # while epsillons!=last_epsillons or not ((TMax>last_Tmax-1e-3) and (TMax< last_Tmax+1e-3)):
    #     last_Tmax = TMax
    #     last_epsillons = epsillons
    #     ARRAY_OF_TMAXES = generate_TMax_gradient_mesh(4)

    #     results = []

    #     run_gradient_Tmax_optimization = partial(gradient_TMax_optimization, lambdas, epsillons, [5.0, 1.0, 0.5, 0,1], 1)

    #     with ProcessPoolExecutor(max_workers=4) as executor:
    #         for res in executor.map(run_gradient_Tmax_optimization, ARRAY_OF_TMAXES):
    #             results.append(res)
    #     with open('Tmaxes_vs_mean_times_gradient_HOT.pkl', 'wb') as f:
    #         pickle.dump(results, f)
    #     TMax, mean_wait_time = anylize_gradient_TMax_optimization('Tmaxes_vs_mean_times_gradient_HOT.pkl')

    #     ARRAY_OF_EPSILLONS = generate_epsillon_gradient_mesh(TMax*10)


    #     print(results)
    #     results = []

    #     run_gradient_epsillon_optimization = partial(gradient_epsillon_optimization, lambdas, TMax, [3.0, 2.0, 1.0], 1)

    #     with ProcessPoolExecutor(max_workers=4) as executor:
    #         for res in executor.map(run_gradient_epsillon_optimization, ARRAY_OF_EPSILLONS):
    #             results.append(res)
    #     with open('Epsillons_vs_mean_times_gradient_HOT.pkl', 'wb') as f:
    #         pickle.dump(results, f)
    #     epsillons, mean_wait_time = anylize_gradient_epsillons_optimization('Epsillons_vs_mean_times_gradient_HOT.pkl')
    #     #print(epsillons, mean_wait_time)

    #     print(f'Results\nMean wait time: {mean_wait_time}\nTmax: {TMax}\nEpsillons: {epsillons}')
    #     print(results)

    # print(f'Results\nMean wait time: {mean_wait_time}\nTmax: {last_Tmax}\nEpsillons: {last_epsillons}')

    # print('-------------Optimization under heavy one thread done')

    # simulation = System((5,5), 20)
    # lambdas = (1,1)

    # t = np.zeros(NUMBER_OF_THREADS)
    # while True: #Income generation
    #     array_tau = np.random.uniform(size=NUMBER_OF_THREADS)
    #     array_tau = -np.log(array_tau)/lambdas
    #     t += array_tau
    #     if np.all(t > T_END):
    #         break
    #     for i in range(NUMBER_OF_THREADS):
    #         if t[i]<= T_END:
    #             random_size = np.random.uniform()
    #             if random_size < PROBABILITY_OF_SMALL_GROUP:
    #                 simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
    #             else:
    #                 simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))

    # simulation.run()

    # times = [snap[0] for snap in simulation.snapshots]
    # queues_lengths = [snap[3] for snap in simulation.snapshots]
    # mean_queue_lenghs = [snap[4] for snap in simulation.snapshots]
    # mean_wait_times = [snap[5] for snap in simulation.snapshots]
    # mean_state_duration = [snap[2] for snap in simulation.snapshots]
    # draw_all_graphs(snapshots=simulation.snapshots, lambdas= lambdas)

    # result12 = check_if_stationary_v2(mean_queue_lenghs,mean_wait_times,mean_state_duration,25,0.05,0.05,0.05)

    # result_rao = check_if_stationary_with_hamed_rao_test(mean_queue_lenghs)

    # try:
    #     print("Rao:", result_rao, times[result_rao[1]])
    # except:
    #     print("Rao:", result_rao)
    # try:
    #     print("Four dots", result12, times[result12[1]])
    # except:
    #     print("Four dots", result12)




    # queues_lengths = [snap[3] for snap in simulation.snapshots]
    # mean_queues_lengths = [snap[4] for snap in simulation.snapshots]
    # print(is_stationary(queues_lengths,250,0.7), is_stationary_v2(mean_queues_lengths))

    # lambdas = (2,70,1)
    # epsillons = (5,5,5)

    # results = []
    # ARRAY_OF_LAMBDAS = generate_lambda_mesh(0, 100, 10)

    # name = "Demo_Lambdas_vs_overload_100_GENERAL"

    # run_stationary = partial(safe_run_simulation_for_stationary_mode, epsillons, 20)

    # with ProcessPoolExecutor(max_workers=12) as executor:
    #     for res in executor.map(run_stationary, ARRAY_OF_LAMBDAS):
    #         results.append(res)
    # with open(name+'.pkl', 'wb') as f:
    #     pickle.dump(results, f)

    # draw_lambdas_vs_overload(name)




    epsillons = (5,5,5)

    results = []
    ARRAY_OF_LAMBDAS = generate_lambda_mesh_2d(1, 100, 2)
    ARRAY_OF_LAMBDAS_FLATTENED = list(chain.from_iterable(ARRAY_OF_LAMBDAS))


    name = "Lambdas_vs_overload_full_w_uncertainty"

    run_stationary = partial(safe_run_simulation_for_stationary_mode_v2, epsillons, 20, 3)

    # Get the list of logical CPUs
    logical_cpus = list(range(psutil.cpu_count()))

    # Define the set of CPUs to use (e.g., first 6 real cores)
    real_cores = set([0,2,4,6,8,10])

    # Set the CPU affinity for the current process
    psutil.Process(os.getpid()).cpu_affinity(list(real_cores))

    # with ProcessPoolExecutor(max_workers=12) as executor:
    #     for res in executor.map(run_stationary, ARRAY_OF_LAMBDAS_FLATTENED):
    #         results.append(res)
    #         print("curr lambda_pair= ", res[1])
    # with open(name+'.pkl', 'wb') as f:
    #     pickle.dump(results, f)



    with open(name+'.pkl', 'rb') as f:
        results = pickle.load(f)
    # lambdas = [lambda_pair
    #             for _, r in results
    #             for _, lambda_pair in r.values()]
    # verdicts = [verdict
    #             for _, r in results
    #             for verdict, _ in r.values()]


    lambdas = [lambda_pair
               for _, lambda_pair, _ in results]
    verdicts = [verdict for verdict, _, _ in results]
    certainty = [np.abs(2*certainty - 3) for _, _, certainty in results]





    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)

    x, y = zip(*lambdas)

    colors = ['green' if verdict else 'red' for verdict in verdicts]

    plt.figure(figsize=(10,10))
    plt.scatter(x,y,c= colors)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_full_w_uncertainty={T_TUNE}.png"), dpi=200)


    r_results = rotate_points(results)
    r_lambdas = [lambda_pair
                for _, lambda_pair, _ in r_results]
    r_verdicts = [verdict for verdict, _, _ in r_results]
    r_colors = ['green' if verdict else 'red' for verdict in r_verdicts]
    rx,ry = zip(*r_lambdas)
    plt.figure(figsize=(10,10))
    plt.scatter(rx, ry, c=r_colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.ylim(0, 85)
    plt.title(f"Lambdas Rotated")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_rotated_w_uncertainty.png"), dpi=200)
    plt.close()


    filtered = filter_unsymmetrical_in_rotated_coords(
        r_results, tol=1e-6
    )

    if filtered:
        rf_lambdas = [lambda_pair
                    for _, lambda_pair, _ in filtered]
        rf_verdicts = [verdict for verdict, _, _ in filtered]
        rf_certainty = [np.abs(2*certainty - 3) for _, _, certainty in filtered ]
        rfx,rfy = zip(*rf_lambdas)
        rf_colors = ['green' if verdict else 'red' for verdict in rf_verdicts]
    else:
        raise RuntimeError("There is nothing after filtering!")

    plt.figure(figsize=(10,10))
    plt.scatter(rfx, rfy, c=rf_colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.ylim(0, 85)
    plt.title(f"Lambdas Rotated")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_rotated_and_filtered_w_uncertainty.png"), dpi=200)
    plt.close()


    boundary_points = [(x, y) for _, (x, y), _ in get_boundary_points(results)]
    rf_boundary_points =  [(x, y) for _, (x, y), _ in get_boundary_points(filtered)]

    xb, yb = zip(*rf_boundary_points)

    plt.figure(figsize=(10,10))
    plt.scatter(xb, yb, c="green")
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.ylim(0, 85)
    plt.title(f"Lambdas Rotated")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"boundary_rotated_and_filtered_w_uncertainty.png"), dpi=200)
    plt.close()

    #Boundary regression

    degrees = [2, 3, 4, 5, 6, 7,8,9,10,11, 12]
    models = [PolynomialBoundaryRegression(degree) for degree in degrees]
    for model in models:
        model.fit(boundary_points, dependent_axis=1)
        print(model.get_info())

    x_values = np.linspace(0.1, 100, 10000)

    predicted_boundaries = [models[3].predict(x_values), models[9].predict(x_values)]

    plt.figure(figsize=(10, 10))

    for predicted_boundary, degree in zip(predicted_boundaries, [models[3].degree, models[9].degree]):
        plt.plot(x_values, predicted_boundary, label=f"Degree {degree}")


    plt.scatter(x, y, c=colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.ylim(0,100)
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_Regression={T_TUNE}.png"), dpi=200)
    plt.close()


    #Classification regression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        classification_report
    )

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        np.asarray(lambdas),
        np.asarray(verdicts, dtype=bool),
        np.asarray(certainty, dtype= int),
        test_size=0.25,
        random_state=42,
        stratify=verdicts
    )

    quadratic_classifier = PolynomialBoundaryClassifier(degree=4)
    quadratic_classifier.fit(X_train, y_train, sample_weight=w_train)

    cubic_classifier = PolynomialBoundaryClassifier(degree=5)
    cubic_classifier.fit(X_train, y_train, sample_weight=w_train)

    test_predictions_quadratic = quadratic_classifier.predict(X_test)
    test_predictions_cubic = cubic_classifier.predict(X_test)

    print("Test accuracy:", accuracy_score(y_test, test_predictions_quadratic))
    print(confusion_matrix(y_test, test_predictions_quadratic))
    print(classification_report(y_test, test_predictions_quadratic))
    print("Test accuracy:", accuracy_score(y_test, test_predictions_cubic))
    print(confusion_matrix(y_test, test_predictions_cubic))
    print(classification_report(y_test, test_predictions_cubic))

    xx = np.linspace(0, 100, 1000)
    yy = np.linspace(0, 100, 1000)

    XX, YY = np.meshgrid(xx, yy)

    # Evaluate classifier at every grid point
    grid_points = np.column_stack((XX.ravel(), YY.ravel()))

    grid_results_quadratic = quadratic_classifier.decision_function(grid_points).reshape(XX.shape)
    grid_results_cubic = cubic_classifier.decision_function(grid_points).reshape(XX.shape)


    plt.figure(figsize=(10, 10))

    for r,color in zip([grid_results_quadratic, grid_results_cubic], ['purple', 'blue']):
        plt.contour(
            XX, YY, r,
            levels=[0],
            colors=color,
            linewidths=2
        )

    plt.scatter(x, y, c=colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_Classifier_weighted={T_TUNE}.png"), dpi=200)
    plt.close()

    #RBF regression
    rbf = RBFBoundaryRegression(
        kernel="thin_plate_spline",
        smoothing=0.01
    )

    rbf.fit(boundary_points, dependent_axis=1)

    print(rbf.get_info())

    x_values = np.linspace(0.1, 100, 10000)

    predicted_boundary = rbf.predict(x_values)

    plt.figure(figsize=(10, 10))


    plt.plot(x_values, predicted_boundary, label=f"RBF, kernel={rbf.kernel}, smoothing={rbf.smoothing}")

    plt.scatter(x, y, c=colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_RBF={T_TUNE}.png"), dpi=200)
    plt.close()

    #Gaussian regression
    gpr = GaussianProcessBoundaryRegression(kernel = 'matern', length_scale = 3.0,nu = 1.5, alpha=1e-4)
    gpr.fit(boundary_points, dependent_axis=1)

    print(gpr.get_info())

    x_values = np.linspace(0.1, 100, 10000)

    predicted_boundaries, uncertanty = gpr.predict(x_values, return_std=True)

    plt.figure(figsize=(10, 10))


    plt.plot(x_values, predicted_boundaries, label=f"GPR, kernel={gpr.kernel_type}, \nlength_scale={gpr.length_scale}, \nalpha={gpr.alpha}, \nnu={gpr.nu}, \nn_restarts_optimizer={gpr.n_restarts_optimizer}")

    plt.fill_between(
        x_values,
        predicted_boundaries - 1.96 * uncertanty,
        predicted_boundaries + 1.96 * uncertanty,
        alpha=0.3,
        label="95% uncertainty interval"
    )

    plt.scatter(x, y, c=colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_GPR={T_TUNE}.png"), dpi=200)
    plt.close()

    #ROTATED----------------------------------------------------------------------------------------------
    print("ROTATED----------------------------------------------------------------------------------------------")

    degrees = [2, 3, 4, 5, 6, 7,8,9,10,11, 12]
    models = [PolynomialBoundaryRegression(degree) for degree in degrees]
    for model in models:
        model.fit(rf_boundary_points, dependent_axis=1)
        print(model.get_info())

    x_values = np.linspace(-100, 100, 10000)

    predicted_boundaries = [models[2].predict(x_values),models[5].predict(x_values), models[9].predict(x_values)]

    plt.figure(figsize=(10, 10))

    for predicted_boundary, degree in zip(predicted_boundaries, [models[2].degree, models[5].degree, models[9].degree]):
        plt.plot(x_values, predicted_boundary, label=f"Degree {degree}")

    plt.scatter(rfx, rfy, c=rf_colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.ylim(0, 85)
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_Regression_ROTATED={T_TUNE}.png"), dpi=200)
    plt.close()

    # Classification regression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        classification_report
    )

    X_train, X_test, y_train, y_test, w_train, _ =train_test_split(
        np.asarray(list(zip(rfx,rfy))),
        np.asarray(rf_verdicts, dtype=bool),
        np.asarray(rf_certainty, dtype=int),
        test_size=0.1,
        random_state=42,
        stratify=rf_verdicts
    )

    print(y_train)

    quadratic_classifier = PolynomialBoundaryClassifier(degree=8)
    quadratic_classifier.fit(X_train, y_train, sample_weight=w_train)

    cubic_classifier = PolynomialBoundaryClassifier(degree=9)
    cubic_classifier.fit(X_train, y_train, sample_weight=w_train)

    test_predictions_quadratic = quadratic_classifier.predict(X_test)
    test_predictions_cubic = cubic_classifier.predict(X_test)

    print("Test accuracy:", accuracy_score(y_test, test_predictions_quadratic))
    print(confusion_matrix(y_test, test_predictions_quadratic))
    print(classification_report(y_test, test_predictions_quadratic))
    print("Test accuracy:", accuracy_score(y_test, test_predictions_cubic))
    print(confusion_matrix(y_test, test_predictions_cubic))
    print(classification_report(y_test, test_predictions_cubic))

    xx = np.linspace(-100, 100, 1000)
    yy = np.linspace(0, 100, 1000)

    XX, YY = np.meshgrid(xx, yy)

    # Evaluate classifier at every grid point
    grid_points = np.column_stack((XX.ravel(), YY.ravel()))

    grid_results_quadratic = quadratic_classifier.decision_function(grid_points).reshape(XX.shape)
    grid_results_cubic = cubic_classifier.decision_function(grid_points).reshape(XX.shape)


    plt.figure(figsize=(10, 10))

    for r,color in zip([grid_results_quadratic, grid_results_cubic], ['purple', 'blue']):
        plt.contour(
            XX, YY, r,
            levels=[0],
            colors=color,
            linewidths=2
        )

    plt.scatter(rfx, rfy, c=rf_colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_Classifier_ROTATED_weighted={T_TUNE}.png"), dpi=200)
    plt.close()

    #RBF regression
    rbf = RBFBoundaryRegression(
        kernel="thin_plate_spline",
        smoothing=0.1
    )

    rbf.fit(rf_boundary_points, dependent_axis=1)

    print(rbf.get_info())

    x_values = np.linspace(-100, 100, 10000)

    predicted_boundary = rbf.predict(x_values)

    plt.figure(figsize=(10, 10))


    plt.plot(x_values, predicted_boundary, label=f"RBF, kernel={rbf.kernel}, smoothing={rbf.smoothing}")

    plt.scatter(rfx, rfy, c=rf_colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.ylim(0, 85)
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_RBF_ROTATED={T_TUNE}.png"), dpi=200)
    plt.close()

    #Gaussian regression
    gpr = GaussianProcessBoundaryRegression(kernel = 'matern', length_scale = 3.0, nu=2.5, alpha=1e-1)
    gpr.fit(rf_boundary_points, dependent_axis=1)

    print(gpr.get_info())
    print(gpr.model_.kernel_)
    expression = gpr.get_symbolic_expression(variable_names=["lambda_1"])

    symbolic_func = sp.lambdify(
        'lambda_1',
        expression,
        modules='numpy'
    )

    print(expression)
    from pysr import PySRRegressor

    # Генерируем точки из обученного GPR
    X = np.linspace(
        gpr.training_X_[:, 0].min(),
        gpr.training_X_[:, 0].max(),
        1000
    ).reshape(-1, 1)

    y = gpr.predict(X)

    # Символьная регрессия
    sr = PySRRegressor(
        niterations=100,
        populations=20,
        population_size=50,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["square", "sqrt", "exp", "log"],
        maxsize=20,
        model_selection="best",
        loss="L2DistLoss()",
        verbosity=1
    )

    sr.fit(X, y)

    # Лучшая найденная формула
    print(sr.sympy())
    print(sr.latex())

    x_values = np.linspace(-100, 100, 10000)

    predicted_boundary, uncertanty = gpr.predict(x_values, return_std=True)

    print(np.max(np.abs(symbolic_func(x_values) - predicted_boundary)))

    plt.figure(figsize=(10, 10))


    plt.plot(x_values, predicted_boundary, label=f"GPR, kernel={gpr.kernel_type}, \nlength_scale={gpr.length_scale}, \nalpha={gpr.alpha}, \nnu={gpr.nu}, \nn_restarts_optimizer={gpr.n_restarts_optimizer}")

    plt.fill_between(
        x_values,
        predicted_boundary - 1.96 * uncertanty,
        predicted_boundary + 1.96 * uncertanty,
        alpha=0.3,
        label="95% uncertainty interval"
    )

    plt.scatter(rfx, rfy, c=rf_colors)
    plt.xlabel("Lambda 1")
    plt.ylabel("Lambda 2")
    plt.ylim(0, 85)
    plt.title(f"Lambdas vs Stationary. SPEED = {CONNECTION_SPEED}pkg/s")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f"lambdas_vs_stationarity_2d_T_TUNE_GPR_ROTATED={T_TUNE}.png"), dpi=200)
    plt.close()



    # simulation = System((tuple([5]*3)), 4.0)
    # simulation_with_initial_queues = System(tuple([5]*3), 4.0)
    # simulation_with_initial_queues.threads_queues = [RingBuffer(1000000, 1000) for n in range(NUMBER_OF_THREADS)]
    # lambdas = (100,5,1)

    # t = np.zeros(NUMBER_OF_THREADS)
    # while True: #Income generation
    #     array_tau = np.random.uniform(size=NUMBER_OF_THREADS)
    #     array_tau = -np.log(array_tau)/ lambdas
    #     t += array_tau
    #     if np.all(t > T_END):
    #         break
    #     for i in range(NUMBER_OF_THREADS):
    #         if t[i]<= T_END:
    #             random_size = np.random.uniform()
    #             if random_size < PROBABILITY_OF_SMALL_GROUP:
    #                 simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
    #                 simulation_with_initial_queues.schedule_event(IncomeEvent(t[i],SIZE_OF_SMALL_GROUP,i))
    #             else:
    #                 simulation.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))
    #                 simulation_with_initial_queues.schedule_event(IncomeEvent(t[i],SIZE_OF_BIG_GROUP,i))


    # simulation.run()
    # simulation_with_initial_queues.run()

    # times = [snap[0] for snap in simulation.snapshots]
    # queues_lengths = [snap[3] for snap in simulation.snapshots]
    # mean_queue_lenghs = [snap[4] for snap in simulation.snapshots]
    # mean_wait_times = [snap[5] for snap in simulation.snapshots]
    # mean_state_duration = [snap[2] for snap in simulation.snapshots]
    # draw_all_graphs(snapshots=simulation.snapshots, lambdas= lambdas)

    # times_with_initial_queues = [snap[0] for snap in simulation_with_initial_queues.snapshots]
    # mean_queue_lenghs_with_initial_queues = [snap[4] for snap in simulation_with_initial_queues.snapshots]
    # mean_wait_times_with_initial_queues = [snap[5] for snap in simulation_with_initial_queues.snapshots]
    # mean_state_duration_with_initial_queues = [snap[2] for snap in simulation_with_initial_queues.snapshots]
    # draw_all_graphs(snapshots=simulation_with_initial_queues.snapshots, lambdas= lambdas,postfix= "with_initial_queues")

    # result12 = check_if_stationary_v2(mean_queue_lenghs,mean_wait_times,mean_state_duration,25,0.05,0.05,0.05)
    # result_phanthom = check_if_stationary_with_phanthom_sim(mean_queue_lenghs, mean_queue_lenghs_with_initial_queues, 0.01)


    # result_rao = check_if_stationary_with_hamed_rao_test(mean_queue_lenghs)

    # try:
    #     print("Rao:", result_rao, times[result_rao[1]])
    # except:
    #     print("Rao:", result_rao)
    # try:
    #     print("Four dots", result12, times[result12[1]])
    # except:
    #     print("Four dots", result12)

    # try:
    #     print("Phantom sim", result_phanthom, times[result_phanthom[1]], times_with_initial_queues[result_phanthom[1]])
    # except:
    #     print("Phantom sim", result_phanthom)


if __name__=='__main__':
    main()
