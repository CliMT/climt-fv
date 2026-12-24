#set terminal pdf enhanced color "'Verdana,bold,20'"
set terminal postscript eps enhanced color  "'Verdana,bold,14'"
set out "div.eps"
set size 2.1,4.1

set multiplot #layout 3,2

set boxwidth 0.75 absolute
set style fill solid 1.00 border -1
set style data histogram
set style histogram cluster gap 1
set xtics nomirror rotate by -30 font ",20"
set mxtics 2
set grid
set yrange [0.0:0.35]
set xlabel " "


set title "Divergent flow" font "Helvetica,32"
set size 2.0,0.9
set origin 0.0,3.2
set key outside horizontal font ",20"
set ylabel "l_2" font ",20"
plot 'all.txt' using ($18) t "un",'' using ($22):xtic(2) t "sp",\
'' using  ($0-0.161):((0.339)):18 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((0.339)):22 w labels right rotate by 90 offset 0,0.5  t ''

set size 2.0,1.0
set origin 0.0,2.1
set ylabel "l_{/Symbol \245}" font "Helvetica,30"
unset title
plot 'all.txt' using ($19) t "un",'' using ($23):xtic(2) t "sp",\
'' using  ($0-0.161):((0.339)):19 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((0.339)):23 w labels right rotate by 90 offset 0,0.5  t ''

set yrange [-0.6:0.25]
set size 2.0,1.0
set origin 0.0,1.05
set ylabel "{/Symbol \146}_{min}" font "Helvetica,30"
plot 'all.txt' using ($20) >-0.99? ($20):0.0 t "un",'' using ($24) >-0.99? ($24):0.0:xtic(2) t "sp",\
'' using  ($0-0.161):((0.22)):20 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((0.22)):24 w labels right rotate by 90 offset 0,0.5  t ''

set yrange [-0.25:0.075]
set size 2.0,1.0
set origin 0.0,0.02
set ylabel "{/Symbol \146}_{max}" font "Helvetica,30"
plot 'all.txt' using ($20) >-0.99? ($21):0.0 t "un",'' using ($25) >-0.99? ($25):0.0:xtic(2) t "sp",\
'' using  ($0-0.161):((0.065)):21 w labels right rotate by 90 offset 0,0.5  t '',\
'' using  ($0+0.17):((0.065)):25 w labels right rotate by 90 offset 0,0.5  t ''


